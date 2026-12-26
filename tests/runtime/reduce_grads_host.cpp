// Run the device's window schedule with one host thread per rank and an independent, unwindowed reference.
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
using ascend_deepep::lb::kPull;
using ascend_deepep::lb::Plan;
using Mapping = std::vector<std::vector<int32_t>>;
using Rows = std::vector<std::vector<float>>;
constexpr uint32_t kExperts = 3;

struct Team {
    explicit Team(uint32_t world) : window(world), writer(world, -1) {}

    Rows window;
    std::vector<int32_t> writer;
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
            std::fill(team.writer.begin(), team.writer.end(), -1);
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
        if (count > capacity) std::abort();
        const auto& data = kPull ? sources[rank] : targets[rank];
        auto& local = team.window[rank];
        local.resize(count);
        for (uint64_t i = 0; i < count; ++i) local[i] = data.at(start + i);
    }

    void Reduce(uint32_t peer, uint64_t src, uint64_t dst, uint32_t count)
    {
        std::lock_guard<std::mutex> lock(team.mutex);
        if (!kPull) {
            // A mutex guards the host model. Also check the device's single-sender invariant explicitly.
            auto& writer = team.writer.at(peer);
            if (writer != -1 && writer != static_cast<int32_t>(rank)) std::abort();
            writer = static_cast<int32_t>(rank);
        }
        const auto& from = kPull ? team.window.at(peer) : sources[rank];
        auto& to = kPull ? targets[rank] : team.window.at(peer);
        for (uint32_t i = 0; i < count; ++i) to.at(dst + i) += from.at(src + i);
    }

    void Store(uint64_t start, uint64_t count)
    {
        std::lock_guard<std::mutex> lock(team.mutex);
        for (uint64_t i = 0; i < count; ++i) targets[rank].at(start + i) = team.window[rank].at(i);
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
    if (targets != expected) {
        std::cerr << "Reduction mismatch, world=" << world << " slots=" << slots << " hidden=" << hidden
                  << " capacity=" << capacity << '\n';
        std::exit(EXIT_FAILURE);
    }
}
// Exercise a row larger than one UDMA request and offsets above 4 GiB
// without allocating the corresponding tensors.
struct LargeRow {
    uint64_t hidden, received = 0;
    bool Leader() const { return true; }
    void Sync() {}
    void Stage(uint64_t, uint64_t) {}
    void Store(uint64_t, uint64_t) {}
    int32_t Expert(uint32_t, uint32_t slot) const { return slot == 16 ? 16 : -1; }
    void Reduce(uint32_t peer, uint64_t src, uint64_t dst, uint32_t count)
    {
        if (peer != 0 || src != 16 * hidden + received || dst != src || !count ||
            count > (256U << 20) / sizeof(float) || count % 8) std::abort();
        received += count;
    }
};
}  // namespace

int main()
{
    LargeRow row{(1ULL << 26) + 8};
    Plan{row.hidden, 17 * row.hidden, 17, 17, 0, 1}.Run(row);
    if (row.received != row.hidden) return EXIT_FAILURE;

    for (int32_t n : {1, 2, 4}) {
        Check(Mapping(n), 24, 16);
        Check(Mapping(n, std::vector<int32_t>(2, -1)), 24, 32);
        Mapping mixed(n);
        for (int32_t r = 0; r < n; ++r) mixed[r] = {0, 3 * ((r + 1) % n) + 2, -1, 0, 3 * r + 1};
        for (uint64_t capacity : {16, 24, 40, 72, 128, 256}) Check(mixed, 24, capacity);
        Mapping sparse(n, std::vector<int32_t>(1, -1));
        sparse.back()[0] = 1;
        Check(sparse, 3080, 512);
    }
}
