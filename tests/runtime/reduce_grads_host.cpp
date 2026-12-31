// Exercise both device schedules with one host thread per rank and an independent reference.
#include "common/reduce_grads.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

namespace {
using ascend_deepep::lb::Plan;
using Mapping = std::vector<std::vector<int32_t>>;
using Rows = std::vector<std::vector<float>>;
constexpr uint32_t kExperts = 3;

struct Team {
    explicit Team(uint32_t world) : window(world) {}

    Rows window;
    std::mutex mutex;
    std::condition_variable ready;
    uint32_t arrived = 0;
    uint32_t phase = 0;
};

struct Ops {
    Team& team;
    const Mapping& mapping;
    const Rows& sources;
    Rows& targets;
    uint32_t rank;
    uint64_t capacity;

    bool Leader() const
    {
        return true;
    }

    int32_t Expert(uint32_t borrower, uint32_t slot) const
    {
        return mapping.at(borrower).at(slot);
    }

    void Sync()
    {
        std::unique_lock<std::mutex> lock(team.mutex);
        const auto phase = team.phase;
        if (++team.arrived == mapping.size()) {
            team.arrived = 0;
            ++team.phase;
            team.ready.notify_all();
        } else if (!team.ready.wait_for(lock, std::chrono::seconds(5), [&] { return phase != team.phase; })) {
            std::cerr << "Rank " << rank << " timed out at barrier " << phase << '\n';
            std::exit(EXIT_FAILURE);
        }
    }

    void Stage(uint64_t start, uint64_t count)
    {
        std::lock_guard<std::mutex> lock(team.mutex);
        if (!capacity || count > capacity) std::abort();
        const auto& data = sources[rank];
        auto& local = team.window[rank];
        local.resize(count);
        for (uint64_t i = 0; i < count; ++i) local[i] = data.at(start + i);
    }

    void Reduce(uint32_t peer, uint64_t src, uint64_t dst, uint32_t count)
    {
        std::lock_guard<std::mutex> lock(team.mutex);
        // Direct reads may start only after all ranks have published their input.
        if (!capacity && team.phase % 2 != 1) std::abort();
        const auto& from = capacity ? team.window.at(peer) : sources.at(peer);
        auto& to = targets[rank];
        for (uint32_t i = 0; i < count; ++i) to.at(dst + i) += from.at(src + i);
    }
};

void Check(const Mapping& mapping, uint64_t hidden, uint64_t capacity)
{
    const auto world = static_cast<uint32_t>(mapping.size());
    const auto slots = static_cast<uint32_t>(mapping.front().size());
    Team team(world);
    Rows sources(world, std::vector<float>(slots * hidden));
    Rows targets(world, std::vector<float>(kExperts * hidden));
    for (uint32_t r = 0; r < world; ++r) {
        for (uint64_t i = 0; i < slots * hidden; ++i) sources[r][i] = float(1 + (r * 487 + i * 73) % 4093);
        for (uint64_t i = 0; i < kExperts * hidden; ++i) targets[r][i] = -float(1 + r * 127 + i);
    }

    // The oracle assigns complete rows by global ID, independent of transfer direction and scheduling.
    auto expected = targets;
    for (uint32_t b = 0; b < world; ++b) {
        for (uint32_t s = 0; s < slots; ++s) {
            const int32_t id = mapping[b][s];
            if (id == -1) continue;
            for (uint64_t i = 0; i < hidden; ++i) {
                expected[id / kExperts][(id % kExperts) * hidden + i] += 2 * sources[b][s * hidden + i];
            }
        }
    }

    std::vector<std::thread> ranks;
    for (uint32_t r = 0; r < world; ++r) {
        ranks.emplace_back([&, r] {
            Ops ops{team, mapping, sources, targets, r, capacity};
            Plan plan{hidden, capacity, kExperts, slots, r, world};
            plan.Run(ops);
            plan.Run(ops);
        });
    }
    for (auto& thread : ranks) thread.join();
    const auto windows = capacity ? (slots * hidden + capacity - 1) / capacity : 0;
    const auto barriers = slots == 0 ? 0 : (capacity ? 1 + 2 * windows : 2);
    if (team.phase != 2 * barriers) std::abort();
    if (targets != expected) {
        std::cerr << "Reduction mismatch, world=" << world << " slots=" << slots << " hidden=" << hidden
                  << " capacity=" << capacity << '\n';
        std::exit(EXIT_FAILURE);
    }
}
// Exercise the 256 MiB request boundary and offsets exceeding 2^32 elements
// without allocating the corresponding tensors.
struct LargeRow {
    static constexpr uint32_t kSlot = 65;
    uint64_t hidden, received = 0;
    bool leader = true;
    uint32_t syncs = 0, stages = 0;
    bool Leader() const
    {
        return leader;
    }
    void Sync()
    {
        ++syncs;
    }
    void Stage(uint64_t start, uint64_t count)
    {
        if (start != 0 || count != (kSlot + 1) * hidden) std::abort();
        ++stages;
    }
    int32_t Expert(uint32_t peer, uint32_t slot) const
    {
        return peer != 0 && slot == kSlot ? static_cast<int32_t>(kSlot - 1) : -1;
    }
    void Reduce(uint32_t peer, uint64_t src, uint64_t dst, uint32_t count)
    {
        const uint64_t offset = received % hidden;
        if (peer != 1 + received / hidden || src != kSlot * hidden + offset || dst != (kSlot - 1) * hidden + offset ||
            count != std::min<uint64_t>(hidden - offset, (256U << 20) / sizeof(float)))
            std::abort();
        received += count;
    }
};
}  // namespace

int main()
{
    constexpr uint64_t limit = (256ULL << 20) / sizeof(float);
    constexpr uint32_t slots = LargeRow::kSlot + 1;
    for (uint64_t width : {limit - 8, limit, limit + 8, 2 * limit + 8}) {
        for (uint64_t capacity : {uint64_t{0}, slots * width}) {
            Plan plan{width, capacity, slots, slots, 0, 4};
            for (bool leader : {false, true}) {
                LargeRow row{width};
                row.leader = leader;
                plan.Run(row);
                if (row.received != (leader ? 3 * width : 0) || row.stages != (capacity ? 1U : 0U) ||
                    row.syncs != (capacity ? 3U : 2U))
                    return EXIT_FAILURE;
            }
        }
    }

    for (int32_t n : {1, 2, 3, 4}) {
        Check(Mapping(n), 24, 0);
        Check(Mapping(n), 24, 16);
        Check(Mapping(n, std::vector<int32_t>(2, -1)), 24, 0);
        Check(Mapping(n, std::vector<int32_t>(2, -1)), 24, 32);
        Mapping mixed(n);
        for (int32_t r = 0; r < n; ++r) mixed[r] = {0, 3 * ((r + 1) % n) + 2, -1, 0, 3 * r + 1};
        for (uint64_t capacity : {0, 8, 16, 24, 40, 72, 128, 256}) Check(mixed, 24, capacity);
        Mapping sparse(n, std::vector<int32_t>(1, -1));
        sparse.back()[0] = 1;
        Check(sparse, 3080, 0);
        Check(sparse, 3080, 512);
    }
}
