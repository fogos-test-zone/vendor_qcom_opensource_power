/*
 * Copyright (C) 2026 The PenguinOS Project
 * SPDX-License-Identifier: Apache-2.0
 */

#define LOG_TAG "Laminar"

#include "Laminar.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <sys/syscall.h>
#include <thread>
#include <unordered_map>
#include <unistd.h>

#include <android-base/file.h>
#include <android-base/logging.h>
#include <android-base/properties.h>


namespace {

constexpr int kMaxFloor = 1024;
constexpr int kCeiling = 640;
constexpr int kFutileFrames = 8;
// A frame over target raises the floor by this much of the full range per unit of overrun.
constexpr double kRaiseGain = 1.5;
// Frames with room lower it more gently, so one quick frame does not drop a busy session.
constexpr double kLowerGain = 0.4;
// Frames under this share of the target count as having room.
constexpr double kRoomRatio = 0.75;
constexpr int kQuietFramesBeforeLowering = 2;
constexpr int kMinStep = 24;
constexpr int kApplyThreshold = 16;
constexpr int kLoadUpFloor = 512;
// A session that stops reporting frames is idle; its floor drops back after this long.
constexpr auto kIdleReset = std::chrono::milliseconds(150);
// Floor for the first frames after CPU_LOAD_RESET, which HWUI sends when it starts drawing again
// after 100 ms without frames (a new touch, fling or animation). Those frames have no history to
// react to, so starting them at 0 made every gesture miss its first frames.
constexpr int kResetFloor = 384;
// A burst that starts this soon after the previous one ended likely needs a similar floor.
constexpr auto kBurstMemory = std::chrono::milliseconds(1000);

// Start GPU votes at a share of this device's maximum clock, then climb its supported levels.
// Frequencies themselves are discovered from the driver, never copied from another SoC.
constexpr int kGpuMinFloorPercent = 45;
// Frames with GPU time under this share of the target count as having room.
constexpr double kGpuRoomRatio = 0.5;
// GPU limited: SurfaceFlinger composes on the GPU after its CPU work, so both add up.
constexpr double kGpuLateShare = 0.5;
// Lower one step only after about 200 ms of easy frames at 120 Hz
constexpr int kGpuQuietFramesBeforeLowering = 24;
// Each GPU vote expires independently, including when CPU-only reports keep a session alive.
constexpr int kGpuLeaseMs = 250;
constexpr const char* kGpuMinFreqPath = "/sys/class/kgsl/kgsl-3d0/devfreq/min_freq";
// The vote lasts only while frames keep being reported
constexpr int kExpensiveRenderingLeaseMs = 100;
// Vote only for a stream of blurred frames. Single composites, like the ones region sampling
// causes a few times a second on an idle screen, are not worth a GPU floor.
constexpr auto kExpensiveStreamGap = std::chrono::milliseconds(50);
// Input events renew the touch vote about every 100 ms while a finger is down
constexpr int kInteractionGpuLeaseMs = 200;
constexpr int kInteractionCpuLeaseMs = 150;
// Bound launch boost in case the framework does not send launch-end promptly.
constexpr int kLaunchLeaseMs = 800;
// Keep launch floor across the transition reveal after the framework ends Mode::LAUNCH early.
constexpr int kLaunchReleaseTailMs = 150;

constexpr const char* kTopAppUclampMinPath = "/dev/cpuctl/top-app/cpu.uclamp.min";
constexpr int kInteractionUclampMinPct = 25;
constexpr int kLaunchUclampMinPct = 50;

struct CpuClusterConfig {
    const char* availPath;
    const char* minFreqPath;
    int interactionPct;
    int launchPct;
};

constexpr CpuClusterConfig kCpuClusters[] = {
        {
                "/sys/devices/system/cpu/cpufreq/policy0/scaling_available_frequencies",
                "/sys/devices/system/cpu/cpufreq/policy0/scaling_min_freq",
                0,
                55,
        },
        {
                "/sys/devices/system/cpu/cpufreq/policy6/scaling_available_frequencies",
                "/sys/devices/system/cpu/cpufreq/policy6/scaling_min_freq",
                0,
                60,
        },
};

std::vector<int64_t> readSortedFrequencies(const char* path) {
    std::string contents;
    if (!android::base::ReadFileToString(path, &contents)) return {};

    std::istringstream input(contents);
    std::vector<int64_t> frequencies;
    int64_t frequencyHz;
    while (input >> frequencyHz) {
        if (frequencyHz > 0 && frequencyHz <= 10'000'000'000LL) {
            frequencies.push_back(frequencyHz);
        }
    }
    std::sort(frequencies.begin(), frequencies.end());
    frequencies.erase(std::unique(frequencies.begin(), frequencies.end()), frequencies.end());
    return frequencies;
}

int64_t pickPercentStep(const std::vector<int64_t>& frequencies, int percent) {
    if (frequencies.empty()) return 0;
    const int64_t threshold = (frequencies.back() * percent + 99) / 100;
    const auto it = std::lower_bound(frequencies.begin(), frequencies.end(), threshold);
    return it != frequencies.end() ? *it : frequencies.back();
}

// Discover supported GPU levels once; only floor transitions write sysfs afterward.
const std::vector<int64_t>& gpuStepsHz() {
    static const std::vector<int64_t> steps = [] {
        constexpr const char* paths[] = {
                "/sys/class/kgsl/kgsl-3d0/gpu_available_frequencies",
                "/sys/class/kgsl/kgsl-3d0/devfreq/available_frequencies",
        };
        for (const char* path : paths) {
            auto frequencies = readSortedFrequencies(path);
            if (frequencies.empty()) continue;

            const int64_t minimum =
                    (static_cast<int64_t>(frequencies.back()) * kGpuMinFloorPercent + 99) / 100;
            const auto first = std::lower_bound(frequencies.begin(), frequencies.end(), minimum);
            std::vector<int64_t> levels = {0};  // No vote: leave the clock to the governor.
            levels.insert(levels.end(), first, frequencies.end());
            LOG(INFO) << "GPU floor uses " << levels.size() - 1
                      << " driver levels up to " << levels.back() << " Hz";
            return levels;
        }
        LOG(WARNING) << "No readable GPU frequency table; keeping CPU hints without GPU votes";
        return std::vector<int64_t>{0};
    }();
    return steps;
}

struct CpuClusterSteps {
    int64_t steps[3] = {0, 0, 0};  // 0=none, 1=interaction, 2=launch
};

const std::vector<CpuClusterSteps>& cpuClusterSteps() {
    static const std::vector<CpuClusterSteps> clusters = [] {
        std::vector<CpuClusterSteps> result;
        for (const auto& cfg : kCpuClusters) {
            auto freqs = readSortedFrequencies(cfg.availPath);
            CpuClusterSteps entry;
            if (!freqs.empty()) {
                entry.steps[1] = pickPercentStep(freqs, cfg.interactionPct);
                entry.steps[2] = pickPercentStep(freqs, cfg.launchPct);
                LOG(INFO) << cfg.minFreqPath << " steps: interaction=" << entry.steps[1]
                          << " launch=" << entry.steps[2];
            }
            result.push_back(entry);
        }
        return result;
    }();
    return clusters;
}

constexpr uint64_t kKeepAll = 0x18;
constexpr uint64_t kUtilClampMin = 0x20;

struct SchedAttr {
    uint32_t size;
    uint32_t sched_policy;
    uint64_t sched_flags;
    int32_t sched_nice;
    uint32_t sched_priority;
    uint64_t sched_runtime;
    uint64_t sched_deadline;
    uint64_t sched_period;
    uint32_t sched_util_min;
    uint32_t sched_util_max;
};

bool setUtilMin(int32_t tid, int value) {
    SchedAttr attr = {};
    attr.size = sizeof(attr);
    attr.sched_flags = kKeepAll | kUtilClampMin;
    attr.sched_util_min = static_cast<uint32_t>(value);
    attr.sched_util_max = kMaxFloor;
    return syscall(__NR_sched_setattr, tid, &attr, 0) == 0;
}

std::mutex gIdleLock;
std::condition_variable gIdleCv;
std::unordered_map<LaminarController*, std::chrono::steady_clock::time_point> gIdleDeadlines;
std::once_flag gIdleThreadOnce;

// Shared lease lock for GPU min_freq, CPU cluster min_freq, and top-app uclamp.min.
struct GpuVote {
    int step;
    std::chrono::steady_clock::time_point deadline;
};
struct CpuVote {
    int step;
    int uclampMinPct;
    std::chrono::steady_clock::time_point deadline;
};
std::mutex gGpuLock;
std::condition_variable gGpuCv;
std::unordered_map<const void*, GpuVote> gGpuVotes;
std::unordered_map<const void*, CpuVote> gCpuVotes;
std::once_flag gGpuThreadOnce;
int gGpuApplied = 0;
std::string gGpuBaseline;
bool gGpuWriteFailed = false;
std::vector<int64_t> gCpuAppliedFreq;
int gUclampApplied = 0;
std::vector<std::string> gCpuBaseline;
std::string gUclampBaseline;
bool gCpuWriteFailed = false;

// Caller holds gGpuLock. Preserve the pre-existing floor when our last vote ends.
void applyGpuVoteLocked() {
    int top = 0;
    for (const auto& [_, vote] : gGpuVotes) top = std::max(top, vote.step);
    if (top == gGpuApplied) {
        if (top == 0) gGpuBaseline.clear();
        return;
    }
    if (gGpuApplied == 0 && gGpuBaseline.empty() &&
        !android::base::ReadFileToString(kGpuMinFreqPath, &gGpuBaseline)) {
        if (!gGpuWriteFailed) PLOG(WARNING) << "Cannot read GPU minimum frequency";
        gGpuWriteFailed = true;
        return;
    }
    // Do not lower a higher floor that another owner had already requested.
    const std::string value = top == 0 ? gGpuBaseline : std::to_string(std::max<int64_t>(
            gpuStepsHz()[top], std::strtoll(gGpuBaseline.c_str(), nullptr, 10)));
    if (!android::base::WriteStringToFile(value, kGpuMinFreqPath)) {
        if (!gGpuWriteFailed) PLOG(WARNING) << "Cannot write GPU minimum frequency";
        gGpuWriteFailed = true;
        return;
    }
    gGpuWriteFailed = false;
    gGpuApplied = top;
    if (top == 0) gGpuBaseline.clear();
}

bool isBootCompleted() {
#ifdef POWERHAL_BOOT_COMPLETED_PROP
    constexpr char kBootCompletedProp[] = POWERHAL_BOOT_COMPLETED_PROP;
#else
    constexpr char kBootCompletedProp[] = "sys.boot_completed";
#endif
    static std::atomic<bool> completed{false};
    if (!completed.load(std::memory_order_acquire)) {
        if (android::base::GetBoolProperty(kBootCompletedProp, false)) {
            completed.store(true, std::memory_order_release);
        }
    }
    return completed.load(std::memory_order_acquire);
}

bool hasActiveCpuFreqLocked() {
    return std::any_of(gCpuAppliedFreq.begin(), gCpuAppliedFreq.end(),
                       [](int64_t freq) { return freq > 0; });
}

void applyCpuVoteLocked() {
    if (!isBootCompleted()) return;

    int topStep = 0;
    int topUclamp = 0;
    for (const auto& [_, vote] : gCpuVotes) {
        topStep = std::max(topStep, vote.step);
        topUclamp = std::max(topUclamp, vote.uclampMinPct);
    }

    const auto& clusters = cpuClusterSteps();
    if (gCpuBaseline.size() != clusters.size()) {
        gCpuBaseline.resize(clusters.size());
        gCpuAppliedFreq.assign(clusters.size(), 0);
    }
    for (size_t i = 0; i < clusters.size(); ++i) {
        const int64_t targetFreq =
                (topStep > 0 && topStep < 3) ? clusters[i].steps[topStep] : 0;
        if (targetFreq == gCpuAppliedFreq[i]) {
            if (targetFreq == 0) gCpuBaseline[i].clear();
            continue;
        }
        if (gCpuAppliedFreq[i] == 0 && gCpuBaseline[i].empty() &&
            !android::base::ReadFileToString(kCpuClusters[i].minFreqPath, &gCpuBaseline[i])) {
            if (!gCpuWriteFailed) PLOG(WARNING) << "Cannot read " << kCpuClusters[i].minFreqPath;
            gCpuWriteFailed = true;
            gCpuBaseline[i].clear();
            continue;
        }
        const int64_t baseFreq = std::strtoll(gCpuBaseline[i].c_str(), nullptr, 10);
        const std::string val = targetFreq == 0
                ? gCpuBaseline[i]
                : std::to_string(std::max<int64_t>(targetFreq, baseFreq));
        if (!android::base::WriteStringToFile(val, kCpuClusters[i].minFreqPath)) {
            if (!gCpuWriteFailed) PLOG(WARNING) << "Cannot write " << kCpuClusters[i].minFreqPath;
            gCpuWriteFailed = true;
            continue;
        }
        gCpuWriteFailed = false;
        gCpuAppliedFreq[i] = targetFreq;
        if (targetFreq == 0) gCpuBaseline[i].clear();
    }

    if (topUclamp != gUclampApplied) {
        if (gUclampApplied == 0 && gUclampBaseline.empty() &&
            !android::base::ReadFileToString(kTopAppUclampMinPath, &gUclampBaseline)) {
            if (!gCpuWriteFailed) PLOG(WARNING) << "Cannot read " << kTopAppUclampMinPath;
            gCpuWriteFailed = true;
            return;
        }
        const int64_t basePct = std::strtoll(gUclampBaseline.c_str(), nullptr, 10);
        const std::string val = topUclamp == 0
                ? gUclampBaseline
                : std::to_string(std::max<int64_t>(topUclamp, basePct));
        if (!android::base::WriteStringToFile(val, kTopAppUclampMinPath)) {
            if (!gCpuWriteFailed) PLOG(WARNING) << "Cannot write " << kTopAppUclampMinPath;
            gCpuWriteFailed = true;
            return;
        }
        gCpuWriteFailed = false;
        gUclampApplied = topUclamp;
        if (topUclamp == 0) gUclampBaseline.clear();
    } else if (topUclamp == 0) {
        gUclampBaseline.clear();
    }
}

void gpuLeaseLoop() {
    std::unique_lock<std::mutex> lock(gGpuLock);
    while (true) {
        const auto now = std::chrono::steady_clock::now();
        for (auto it = gGpuVotes.begin(); it != gGpuVotes.end();) {
            if (it->second.deadline <= now) it = gGpuVotes.erase(it);
            else ++it;
        }
        for (auto it = gCpuVotes.begin(); it != gCpuVotes.end();) {
            if (it->second.deadline <= now) it = gCpuVotes.erase(it);
            else ++it;
        }
        applyGpuVoteLocked();
        applyCpuVoteLocked();
        if (gGpuVotes.empty() && gGpuApplied == 0 &&
            gCpuVotes.empty() && !hasActiveCpuFreqLocked() && gUclampApplied == 0) {
            gGpuCv.wait(lock);
        } else {
            // Also retry a failed release; an I/O error must not strand a high floor.
            auto next = now + std::chrono::milliseconds(kGpuLeaseMs);
            for (const auto& [_, vote] : gGpuVotes) next = std::min(next, vote.deadline);
            for (const auto& [_, vote] : gCpuVotes) next = std::min(next, vote.deadline);
            gGpuCv.wait_until(lock, next);
        }
    }
}

void setGpuVote(const void* owner, int step, int leaseMs = kGpuLeaseMs) {
    std::call_once(gGpuThreadOnce, [] { std::thread(gpuLeaseLoop).detach(); });
    std::lock_guard<std::mutex> lock(gGpuLock);
    if (step > 0 && step < static_cast<int>(gpuStepsHz().size())) {
        gGpuVotes[owner] = {step, std::chrono::steady_clock::now() +
                                std::chrono::milliseconds(leaseMs)};
    } else {
        gGpuVotes.erase(owner);
    }
    applyGpuVoteLocked();
    gGpuCv.notify_one();
}

void setCpuVote(const void* owner, int step, int uclampMinPct, int leaseMs) {
    if (!isBootCompleted()) return;
    std::call_once(gGpuThreadOnce, [] { std::thread(gpuLeaseLoop).detach(); });
    std::lock_guard<std::mutex> lock(gGpuLock);
    if (step > 0 || uclampMinPct > 0) {
        gCpuVotes[owner] = {step, uclampMinPct,
                            std::chrono::steady_clock::now() +
                                    std::chrono::milliseconds(leaseMs)};
    } else {
        gCpuVotes.erase(owner);
    }
    applyCpuVoteLocked();
    gGpuCv.notify_one();
}

void capVoteLease(const void* owner, int maxRemainingMs) {
    if (maxRemainingMs <= 0) {
        setGpuVote(owner, 0);
        setCpuVote(owner, 0, 0, 0);
        return;
    }
    std::lock_guard<std::mutex> lock(gGpuLock);
    const auto cutoff =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(maxRemainingMs);
    if (auto it = gGpuVotes.find(owner); it != gGpuVotes.end()) {
        it->second.deadline = std::min(it->second.deadline, cutoff);
    }
    if (auto it = gCpuVotes.find(owner); it != gCpuVotes.end()) {
        it->second.deadline = std::min(it->second.deadline, cutoff);
    }
    gGpuCv.notify_one();
}

const int gExpensiveRenderingOwner = 0;
std::atomic<bool> gExpensiveRendering = false;
std::atomic<int64_t> gLastExpensiveFrameNs = 0;
const int gInteractionOwner = 0;
const int gLaunchOwner = 0;

}  // namespace

void laminarIdleLoop() {
    std::unique_lock<std::mutex> lock(gIdleLock);
    while (true) {
        if (gIdleDeadlines.empty()) {
            gIdleCv.wait(lock);
            continue;
        }
        auto next = std::chrono::steady_clock::time_point::max();
        for (const auto& [controller, deadline] : gIdleDeadlines) next = std::min(next, deadline);
        gIdleCv.wait_until(lock, next);
        auto now = std::chrono::steady_clock::now();
        for (auto it = gIdleDeadlines.begin(); it != gIdleDeadlines.end();) {
            if (it->second <= now) {
                // Reset under gIdleLock so a controller being destroyed waits for it.
                it->first->resetIfIdle();
                it = gIdleDeadlines.erase(it);
            } else {
                ++it;
            }
        }
    }
}

LaminarController::LaminarController(const std::vector<int32_t>& threads) : mThreads(threads) {}

LaminarController::~LaminarController() {
    {
        std::lock_guard<std::mutex> lock(gIdleLock);
        gIdleDeadlines.erase(this);
    }
    reset();
}

bool LaminarController::enabled() {
    return true;
}

// Sent just before SurfaceFlinger composes blur or a color conversion on the GPU
void LaminarController::setExpensiveRendering(bool expected) {
    gExpensiveRendering = expected;
    if (!expected) setGpuVote(&gExpensiveRenderingOwner, 0);
}

void LaminarController::interaction(int32_t durationMs) {
    setGpuVote(&gInteractionOwner, 1, std::max(durationMs, kInteractionGpuLeaseMs));
    setCpuVote(&gInteractionOwner, 1, kInteractionUclampMinPct,
               std::max(durationMs, kInteractionCpuLeaseMs));
}

void LaminarController::launch(bool active) {
    if (active) {
        const int step = static_cast<int>(gpuStepsHz().size()) > 2 ? 2 : 1;
        setGpuVote(&gLaunchOwner, step, kLaunchLeaseMs);
        setCpuVote(&gLaunchOwner, 2, kLaunchUclampMinPct, kLaunchLeaseMs);
    } else {
        capVoteLease(&gLaunchOwner, kLaunchReleaseTailMs);
    }
}

void LaminarController::setThreads(const std::vector<int32_t>& threads) {
    std::lock_guard<std::mutex> lock(mLock);
    int floor = mApplied;
    applyLocked(0);
    mThreads = threads;
    mApplied = -1;
    applyLocked(std::max(floor, 0));
}

void LaminarController::setTarget(int64_t targetNanos) {
    std::lock_guard<std::mutex> lock(mLock);
    if (targetNanos > 0) mTargetNanos = targetNanos;
}

void LaminarController::report(int64_t actualNanos, int64_t cpuNanos, int64_t gpuNanos) {
    if (gExpensiveRendering) {
        const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        const int64_t last = gLastExpensiveFrameNs.exchange(now);
        if (now - last < std::chrono::nanoseconds(kExpensiveStreamGap).count()) {
            setGpuVote(&gExpensiveRenderingOwner, 1, kExpensiveRenderingLeaseMs);
        }
    }
    {
        std::lock_guard<std::mutex> lock(mLock);
        // First frame after the session went idle. Sessions that send no CPU_LOAD_RESET, like
        // SurfaceFlinger's, start from the last burst's floor here like rebaseline() does.
        if (mFloor == 0 && mBurstPeak == 0 && mLastBurstPeak > 0 &&
            std::chrono::steady_clock::now() - mLastBurstEnd < kBurstMemory) {
            mFloor = std::min(kCeiling, mLastBurstPeak * 3 / 4);
        }
        // The utilization floor only helps the CPU part of the work. When the session reports the
        // split, GPU bound frames must not raise it.
        const int64_t cpuWork = cpuNanos > 0 ? cpuNanos : actualNanos;
        double ratio = static_cast<double>(cpuWork) / static_cast<double>(mTargetNanos);
        if (ratio > 1.0) {
            mQuietFrames = 0;
            if (mFloor >= kCeiling && ++mFutileFrames >= kFutileFrames) {
                mFloor = kCeiling / 2;
                mFutileFrames = 0;
            } else {
                int step = std::max(kMinStep,
                                    static_cast<int>(kRaiseGain * (ratio - 1.0) * kMaxFloor));
                mFloor = std::min(kCeiling, mFloor + step);
            }
        } else if (ratio < kRoomRatio) {
            mFutileFrames = 0;
            if (++mQuietFrames >= kQuietFramesBeforeLowering) {
                int step = std::max(kMinStep / 2,
                                    static_cast<int>(kLowerGain * (kRoomRatio - ratio) * kMaxFloor));
                mFloor = std::max(0, mFloor - step);
            }
        } else {
            mQuietFrames = 0;
            mFutileFrames = 0;
        }
        mBurstPeak = std::max(mBurstPeak, mFloor);
        applyLocked(mFloor);

        if (gpuNanos > 0) {
            const double gpuRatio =
                    static_cast<double>(gpuNanos) / static_cast<double>(mTargetNanos);
            const double actualRatio =
                    static_cast<double>(actualNanos) / static_cast<double>(mTargetNanos);
            if (gpuRatio > 1.0 || (actualRatio > 1.0 && gpuRatio >= kGpuLateShare)) {
                const int maxLevel = static_cast<int>(gpuStepsHz().size()) - 1;
                const bool farBehind = gpuRatio > 1.5 || actualRatio > 1.5;
                mGpuLevel = std::min(maxLevel, mGpuLevel + (farBehind ? 2 : 1));
                mGpuQuietFrames = 0;
            } else if (gpuRatio < kGpuRoomRatio && actualRatio < kRoomRatio) {
                if (++mGpuQuietFrames >= kGpuQuietFramesBeforeLowering) {
                    mGpuLevel = std::max(0, mGpuLevel - 1);
                    mGpuQuietFrames = 0;
                }
            } else {
                mGpuQuietFrames = 0;
            }
            // Serialize against reset()/pause so an older report cannot resurrect a vote.
            setGpuVote(this, mGpuLevel);
        }
    }
    armIdle();
}

void LaminarController::loadUp() {
    {
        std::lock_guard<std::mutex> lock(mLock);
        mFloor = std::max(mFloor, std::min(kLoadUpFloor, kCeiling));
        applyLocked(mFloor);
    }
    armIdle();
}

void LaminarController::loadSpike() {
    {
        std::lock_guard<std::mutex> lock(mLock);
        mFloor = kCeiling;
        applyLocked(mFloor);
    }
    armIdle();
}

void LaminarController::raiseGpuFloor(int minStep) {
    const int maxLevel = static_cast<int>(gpuStepsHz().size()) - 1;
    if (maxLevel <= 0) return;
    const int target = std::min(maxLevel, minStep);
    {
        std::lock_guard<std::mutex> lock(mLock);
        mGpuLevel = std::max(mGpuLevel, target);
        mGpuQuietFrames = 0;
        setGpuVote(this, mGpuLevel);
    }
    armIdle();
}

void LaminarController::gpuLoadUp() {
    raiseGpuFloor(1);
}

void LaminarController::gpuLoadSpike() {
    const int maxLevel = static_cast<int>(gpuStepsHz().size()) - 1;
    raiseGpuFloor(std::max(2, maxLevel / 2));
}

void LaminarController::rebaseline() {
    {
        std::lock_guard<std::mutex> lock(mLock);
        int floor = kResetFloor;
        if (std::chrono::steady_clock::now() - mLastBurstEnd < kBurstMemory) {
            floor = std::max(floor, mLastBurstPeak * 3 / 4);
        }
        mFloor = std::min(kCeiling, floor);
        mFutileFrames = 0;
        mQuietFrames = 0;
        mBurstPeak = mFloor;
        applyLocked(mFloor);
    }
    armIdle();
}

void LaminarController::armIdle() {
    std::call_once(gIdleThreadOnce, [] { std::thread(laminarIdleLoop).detach(); });
    std::lock_guard<std::mutex> lock(gIdleLock);
    gIdleDeadlines[this] = std::chrono::steady_clock::now() + kIdleReset;
    gIdleCv.notify_one();
}

void LaminarController::resetIfIdle() {
    std::lock_guard<std::mutex> lock(mLock);
    mLastBurstPeak = mBurstPeak;
    mLastBurstEnd = std::chrono::steady_clock::now();
    mBurstPeak = 0;
    mFloor = 0;
    mFutileFrames = 0;
    mQuietFrames = 0;
    applyLocked(0);
    mGpuLevel = 0;
    mGpuQuietFrames = 0;
    setGpuVote(this, 0);
}

void LaminarController::reset() {
    std::lock_guard<std::mutex> lock(mLock);
    mFloor = 0;
    mFutileFrames = 0;
    mQuietFrames = 0;
    applyLocked(0);
    mGpuLevel = 0;
    mGpuQuietFrames = 0;
    setGpuVote(this, 0);
}

void LaminarController::applyLocked(int value) {
    if (mApplied >= 0 && std::abs(value - mApplied) < kApplyThreshold && value != 0) return;
    if (value == mApplied) return;
    for (int32_t tid : mThreads) {
        if (tid <= 0) continue;
        if (!setUtilMin(tid, value) && errno != ESRCH) {
            PLOG(WARNING) << "sched_setattr uclamp.min " << value << " on " << tid;
        }
    }
    mApplied = value;
}
