"use strict";

// Peak dense BF16 with FP32 accumulation, TFLOP/s. Memory bandwidth in GB/s.
// Board names are exact provider identifiers. Never substitute MIG or a different SKU.
const GPUPlanner = (() => {
    const boards = [
        ["GeForce RTX 3090", "RTX 3090", 24, 71.2, 936, true],
        ["GeForce RTX 4090", "RTX 4090", 24, 165.2, 1008, true],
        ["GeForce RTX 5090", "RTX 5090", 32, 209.5, 1792, true],
        ["A40", "A40", 48, 149.7, 696, true],
        ["L40S", "L40S", 48, 362.05, 864],
        ["RTX A6000", "RTX A6000", 48, 154.8, 768],
        ["RTX 6000 Ada Generation", "RTX 6000 Ada", 48, 364, 960],
        ["RTX PRO 6000 Blackwell Server Edition", "RTX PRO 6000 Server", 96, 500, 1597],
        ["RTX PRO 6000 Blackwell Workstation Edition", "RTX PRO 6000 WS", 96, 503.8, 1792],
        ["A100 80GB PCIe", "A100 PCIe", 80, 312, 1935],
        ["A100-SXM4-80GB", "A100 SXM", 80, 312, 2039],
        ["H100 PCIe", "H100 PCIe", 80, 756, 2000],
        ["H100 NVL", "H100 NVL", 94, 835.5, 3900],
        ["H100 80GB HBM3", "H100 SXM", 80, 989.5, 3350],
        ["H200", "H200", 141, 989.5, 4800],
    ].map(([sku, name, vram, tf, bw, supported = false]) => ({
        id: "NVIDIA " + sku,
        name,
        vram,
        tf,
        bw,
        supported,
    }));

    function positive(x) {
        return Number.isFinite(x) && x > 0;
    }
    function nonnegative(x) {
        return Number.isFinite(x) && x >= 0;
    }
    function indexOffers(rows) {
        const byId = new Map();
        for (const row of rows) {
            const board = boards.find((b) => b.id === row.gpu_id);
            if (!board) continue;
            const rate = Number(row.usd_per_gpu_hour);
            if (
                board.vram !== row.vram_gb ||
                !positive(rate) ||
                byId.has(board.id) ||
                !["HIGH", "MEDIUM", "LOW", "NONE"].includes(row.availability)
            ) {
                throw new Error("Проверьте тариф и тип карты " + board.name);
            }
            byId.set(board.id, { ...board, rate, availability: row.availability });
        }
        return [...byId.values()];
    }

    // Sum of per-operation roofline times. A relative scaling proxy, never a timing.
    function work(mode, board) {
        return mode.groups.reduce(
            (sec, [flops, bytes]) => sec + Math.max(flops / (board.tf * 1e12), bytes / (board.bw * 1e9)),
            0,
        );
    }

    function references(profile, history) {
        return history.filter(
            (h) =>
                h.sha256 === profile.sha256 &&
                boards.some((b) => b.id === h.gpu) &&
                Object.hasOwn(profile.modes, h.mode) &&
                positive(h.epochSeconds),
        );
    }

    function validateProfile(p) {
        const count = (n) => Number.isSafeInteger(n) && n > 0;
        if (
            typeof p?.name !== "string" ||
            p.name.length > 128 ||
            !/^[0-9a-f]{64}$/.test(p.sha256) ||
            ![p.channels, p.blocks, p.epochs, p.input, p.target, p.samples, p.batch].every(count) ||
            !["full", "partial", "off"].includes(p.defaultMode) ||
            !p.modes ||
            Object.keys(p.modes).length !== 3 ||
            !["full", "partial", "off"].every((k) => {
                const g = p.modes[k];
                return (
                    count(g?.savedBytes) &&
                    Array.isArray(g.groups) &&
                    g.groups.length > 0 &&
                    g.groups.every(
                        (pair) =>
                            Array.isArray(pair) &&
                            pair.length === 2 &&
                            Number.isSafeInteger(pair[0]) &&
                            pair[0] >= 0 &&
                            count(pair[1]),
                    )
                );
            })
        )
            throw new Error("Ожидается профиль BF16 из profile_refiner.py");
        return p;
    }

    // Use an exact configuration when possible. Otherwise transfer from the closest
    // graph in the same refiner family and keep every resulting time hypothetical.
    function calibrate(target, profiles, history) {
        const exact = references(target, history);
        if (exact.length) return exact;
        const steps = (p) => Math.ceil(p.samples / p.batch);
        const relativeWork = (p, mode, gpu) => work(p.modes[mode], gpu) * steps(p);
        let best = null;
        let distance = Infinity;
        for (const previous of profiles) {
            for (const ref of references(previous, history)) {
                if (ref.transferredFrom || ref.manual) continue;
                const gpu = boards.find((b) => b.id === ref.gpu);
                const ratio =
                    relativeWork(target, target.defaultMode, gpu) / relativeWork(previous, ref.mode, gpu);
                const score = Math.abs(Math.log(ratio));
                if (score >= distance || !positive(ratio)) continue;
                best = {
                    ...ref,
                    sha256: target.sha256,
                    mode: target.defaultMode,
                    epochSeconds: ref.epochSeconds * ratio,
                    transferredFrom: previous.name,
                    sourceSha256: previous.sha256,
                };
                distance = score;
            }
        }
        return best ? [best] : [];
    }

    function plan(profile, offers, history, options) {
        const {
            epochs,
            deadline,
            budget,
            fixedSeconds,
            overhead,
            disk,
            fixedUSD,
            extraGiB,
            slowdown,
            goal,
            supportedOnly,
            mode,
        } = options;
        if (
            !Number.isInteger(epochs) ||
            ![epochs, deadline, budget].every(positive) ||
            ![fixedSeconds, overhead, disk, fixedUSD, extraGiB, slowdown].every(nonnegative) ||
            !["cost", "speed"].includes(goal) ||
            (mode !== "auto" && !Object.hasOwn(profile.modes, mode))
        ) {
            throw new Error("Проверьте ограничения и единицы измерения");
        }
        const refs = references(profile, history);
        if (!refs.length) throw new Error("Нужно время одной эпохи для этой конфигурации");
        const base = refs[0];
        const anchor = boards.find((b) => b.id === base.gpu);
        const anchorWork = work(profile.modes[base.mode], anchor);
        if (!positive(anchorWork)) throw new Error("Некорректный профиль вычислений");
        const baseRate = offers.find((b) => b.id === base.gpu)?.rate;
        const steps = Math.ceil(profile.samples / profile.batch);
        const other = fixedSeconds + epochs * overhead;
        const baseSeconds = Math.ceil(
            other + epochs * base.epochSeconds * (base.transferredFrom ? 1 + slowdown / 100 : 1),
        );
        const baseCost = baseRate ? (baseSeconds * (baseRate + disk)) / 3600 + fixedUSD : null;
        const rows = [];
        for (const board of offers) {
            const rate = board.rate + disk;
            const maxSeconds = Math.min(deadline * 3600, ((budget - fixedUSD) * 3600) / rate);
            const cutoff =
                baseCost === null ? null : (((baseCost - fixedUSD) * 3600) / rate - other) / (epochs * steps);
            for (const [key, graph] of Object.entries(profile.modes)) {
                if (mode !== "auto" && key !== mode) continue;
                const saved = graph.savedBytes / 2 ** 30;
                const needed = saved + extraGiB;
                const ref = refs.find((h) => !h.transferredFrom && h.gpu === board.id && h.mode === key);
                const projected = (base.epochSeconds * work(graph, board)) / anchorWork;
                const epoch = ref ? ref.epochSeconds : projected * (1 + slowdown / 100);
                const seconds = Math.ceil(other + epochs * epoch);
                const cost = (seconds * rate) / 3600 + fixedUSD;
                const reasons = [];
                if (board.availability === "NONE") reasons.push("Нет карт");
                if (needed > board.vram) reasons.push("Память");
                if (supportedOnly && !board.supported) reasons.push("Нет в DOK");
                if (seconds > deadline * 3600) reasons.push("Срок");
                if (cost - budget > 1e-12) reasons.push("Бюджет");
                if (!positive(epoch) || !positive(seconds) || !positive(cost)) reasons.push("Нет расчёта");
                rows.push({
                    board,
                    mode: key,
                    measured: Boolean(ref && !ref.manual),
                    manual: Boolean(ref?.manual),
                    seconds,
                    cost,
                    epoch,
                    step: epoch / steps,
                    saved,
                    needed,
                    cutoff,
                    maxStep: (maxSeconds - other) / (epochs * steps),
                    perThousand: (cost * 1000) / (epochs * profile.samples),
                    reasons,
                    fits: reasons.length === 0,
                });
            }
        }
        rows.sort(
            (a, b) =>
                Number(b.fits) - Number(a.fits) ||
                Number(a.needed > a.board.vram) - Number(b.needed > b.board.vram) ||
                (goal === "cost" ? a.cost - b.cost : a.seconds - b.seconds) ||
                a.cost - b.cost ||
                a.seconds - b.seconds ||
                b.measured - a.measured,
        );
        return {
            rows,
            base,
            baseCost,
            baseSeconds,
            steps,
            other,
            measured: rows.find((r) => r.fits && r.measured) || null,
            choice: rows.find((r) => r.fits) || null,
        };
    }

    return { boards, indexOffers, work, references, validateProfile, calibrate, plan };
})();
if (typeof module !== "undefined") module.exports = GPUPlanner;
