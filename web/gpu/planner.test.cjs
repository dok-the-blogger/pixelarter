"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const api = require("./planner.js");
const [small, medium, large] = api.boards;
const toy = {
    name: "demo",
    sha256: "different-task",
    samples: 33,
    batch: 16,
    modes: Object.fromEntries(
        [
            ["full", 3, 12],
            ["partial", 12, 11],
            ["off", 46, 9],
        ].map(([k, g, t]) => [k, { savedBytes: g * 2 ** 30, groups: [[t * 1e12, 4e8]] }]),
    ),
};
const ref = { sha256: toy.sha256, gpu: large.id, mode: "full", epochSeconds: 30 };
const mk = (b, price = 1, availability = "HIGH") => ({
    gpu_id: b.id,
    vram_gb: b.vram,
    usd_per_gpu_hour: String(price),
    availability,
});
const offers = [mk(small, 0.7), mk(medium, 0.9), mk(large)];
const defaults = {
    epochs: 4,
    deadline: 1,
    budget: 10,
    fixedSeconds: 200,
    overhead: 10,
    fixedUSD: 0.2,
    disk: 0.1,
    extraGiB: 10,
    slowdown: 0,
    mode: "auto",
    goal: "cost",
};
const run = (opts = {}, prices = offers, history = [ref]) =>
    api.plan(toy, api.indexOffers(prices), history, { ...defaults, ...opts });

test("charge the whole rental, including the final short batch and one-off setup", () => {
    const { measured, steps, baseCost } = run();
    assert.equal(steps, 3);
    assert.equal(measured.seconds, 360);
    assert.ok(Math.abs(measured.cost - 0.31) < 1e-12);
    assert.equal(measured.step, 10);
    assert.ok(Math.abs(measured.cutoff - 10) < 1e-12);
    assert.equal(baseCost, measured.cost);
    assert.ok(Math.abs(measured.perThousand - (0.31 * 1000) / 132) < 1e-12);
});
test("memory pressure and unavailable cards never win", () => {
    const eager = run({ mode: "off" });
    assert.equal(eager.choice, null);
    assert.ok(eager.rows.every((r) => r.reasons.includes("Память")));
    assert.equal(run({}, [mk(large, 0.1, "NONE")]).choice, null);
    const external = api.boards.find((b) => !b.supported && b.vram > 64);
    assert.equal(run({ supportedOnly: true }, [mk(external)]).choice, null);
    assert.equal(run({}, [mk(external)]).choice.mode, "off");
});
test("manual times and predictions are separate from observations", () => {
    assert.equal(run({}, offers, [{ ...ref, manual: true }]).measured, null);
    const result = run({ slowdown: 60 }, [mk(large)]);
    assert.equal(result.choice.mode, "full");
    assert.equal(result.measured.seconds, 360);
    assert.equal(run({}, [mk(large)]).choice.mode, "partial");
    assert.throws(() => run({}, offers, [{ ...ref, sha256: "mismatch" }]));
});
test("deadline and unrounded budget cannot be exceeded", () => {
    assert.ok(run({ deadline: 0.1, budget: 0.31, mode: "full" }).measured);
    assert.equal(run({ budget: 0.30999, mode: "full" }).measured, null);
    assert.equal(run({ deadline: 0.09999, mode: "full" }).measured, null);
    assert.equal(run({ budget: 0.01 }).choice, null);
    assert.equal(run({ deadline: 0.01 }).choice, null);
    for (const bad of [0, -1, NaN, Infinity, 2.5]) assert.throws(() => run({ epochs: bad }));
});
test("rank only matching offers, handle missing baseline price", () => {
    assert.deepEqual(api.indexOffers([mk({ ...large, id: large.id + " MIG" })]), []);
    assert.throws(() => api.indexOffers([mk(large), mk(large)]));
    assert.throws(() => api.indexOffers([mk(large, 0)]));
    assert.throws(() => api.indexOffers([mk({ ...large, vram: 1 })]));
    assert.throws(() => api.indexOffers([mk(large, 1, "UNKNOWN")]));
    assert.equal(run({}, [mk(small)]).choice.cutoff, null);
});
test("speed and price can choose different boards", () => {
    const rates = [mk(large, 4), mk(small, 0.25)];
    assert.equal(run({ goal: "speed" }, rates).choice.board.id, large.id);
    assert.equal(run({ goal: "cost" }, rates).choice.board.id, small.id);
});

test("transfer scales workload and never produces a measured candidate", () => {
    const actual = { ...toy, defaultMode: "full" };
    const next = { ...actual, samples: 96, sha256: "next" };
    const far = { ...actual, samples: 1500, sha256: "far" };
    const history = [{ ...ref, sha256: "far" }, ref];
    const refs = api.calibrate(next, [far, actual], history);
    assert.equal(refs[0].sourceSha256, actual.sha256);
    assert.equal(refs[0].epochSeconds, ref.epochSeconds * 2);
    assert.equal(api.calibrate(actual, [actual], history)[0], ref);
    const result = api.plan(next, api.indexOffers(offers), refs, { ...defaults, slowdown: 20 });
    assert.equal(result.measured, null);
    assert.equal(result.rows.find((r) => r.board.id === ref.gpu && r.mode === "full").epoch, 72);
});
test("reject malformed or mislabeled graph imports", () => {
    const p = {
        ...toy,
        sha256: "a".repeat(64),
        channels: 32,
        blocks: 12,
        input: 16,
        target: 8,
        epochs: 8,
        defaultMode: "full",
    };
    assert.equal(api.validateProfile(p), p);
    for (const bad of [
        { modes: {} },
        { batch: -1 },
        { sha256: "x" },
        { defaultMode: "other" },
        { samples: 0 },
    ])
        assert.throws(() => api.validateProfile({ ...p, ...bad }));
});
