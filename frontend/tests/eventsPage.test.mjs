import assert from "node:assert/strict";
import test from "node:test";
import { createEventsPageGuard, loadEventsPage } from "../src/utils/eventsPage.ts";

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

test("normal pagination updates state sequentially", async () => {
  const guard = createEventsPageGuard();
  let currentId = "rec-a";
  const applied = [];
  const errors = [];

  for (const offset of [0, 100, 0]) {
    const ok = await loadEventsPage({
      guard,
      recordingId: "rec-a",
      getCurrentRecordingId: () => currentId,
      limit: 100,
      offset,
      fetcher: async (id, opts) => ({ recording_id: id, offset: opts.offset }),
      onSuccess: (page) => applied.push(page),
      onError: (err) => errors.push(err),
    });
    assert.equal(ok, true);
  }

  assert.deepEqual(applied, [
    { recording_id: "rec-a", offset: 0 },
    { recording_id: "rec-a", offset: 100 },
    { recording_id: "rec-a", offset: 0 },
  ]);
  assert.deepEqual(errors, []);
});

test("ignores stale response after switching recording while request is pending", async () => {
  const guard = createEventsPageGuard();
  let currentId = "rec-a";
  const reqA = deferred();
  const applied = [];
  const errors = [];

  const pendingA = loadEventsPage({
    guard,
    recordingId: "rec-a",
    getCurrentRecordingId: () => currentId,
    limit: 100,
    offset: 100,
    fetcher: () => reqA.promise,
    onSuccess: (page) => applied.push(page),
    onError: (err) => errors.push(err),
  });

  // Switch from A -> B before A's page resolves
  currentId = "rec-b";
  guard.invalidate();

  reqA.resolve({ recording_id: "rec-a", offset: 100 });
  const ok = await pendingA;

  assert.equal(ok, false);
  assert.deepEqual(applied, []);
  assert.deepEqual(errors, []);
});

test("ignores stale response across rapid A -> B -> A switch", async () => {
  const guard = createEventsPageGuard();
  let currentId = "rec-a";
  const reqAOld = deferred();
  const reqANew = deferred();
  const applied = [];

  const pendingOld = loadEventsPage({
    guard,
    recordingId: "rec-a",
    getCurrentRecordingId: () => currentId,
    limit: 100,
    offset: 100,
    fetcher: () => reqAOld.promise,
    onSuccess: (page) => applied.push(page),
    onError: () => {},
  });

  // Rapid switch A -> B -> A
  currentId = "rec-b";
  guard.invalidate();
  currentId = "rec-a";
  guard.invalidate();

  const pendingNew = loadEventsPage({
    guard,
    recordingId: "rec-a",
    getCurrentRecordingId: () => currentId,
    limit: 100,
    offset: 0,
    fetcher: () => reqANew.promise,
    onSuccess: (page) => applied.push(page),
    onError: () => {},
  });

  reqANew.resolve({ recording_id: "rec-a", offset: 0 });
  reqAOld.resolve({ recording_id: "rec-a", offset: 100 });

  assert.equal(await pendingNew, true);
  assert.equal(await pendingOld, false);
  assert.deepEqual(applied, [{ recording_id: "rec-a", offset: 0 }]);
});

test("overlapping pagination clicks keep only the latest response", async () => {
  const guard = createEventsPageGuard();
  const currentId = "rec-a";
  const req100 = deferred();
  const req200 = deferred();
  const applied = [];

  const p100 = loadEventsPage({
    guard,
    recordingId: currentId,
    getCurrentRecordingId: () => currentId,
    limit: 100,
    offset: 100,
    fetcher: () => req100.promise,
    onSuccess: (page) => applied.push(page),
    onError: () => {},
  });

  const p200 = loadEventsPage({
    guard,
    recordingId: currentId,
    getCurrentRecordingId: () => currentId,
    limit: 100,
    offset: 200,
    fetcher: () => req200.promise,
    onSuccess: (page) => applied.push(page),
    onError: () => {},
  });

  req200.resolve({ recording_id: "rec-a", offset: 200 });
  req100.resolve({ recording_id: "rec-a", offset: 100 });

  assert.equal(await p200, true);
  assert.equal(await p100, false);
  assert.deepEqual(applied, [{ recording_id: "rec-a", offset: 200 }]);
});

test("rejects mismatched recording_id payload even if sequence matches", async () => {
  const guard = createEventsPageGuard();
  const applied = [];

  const ok = await loadEventsPage({
    guard,
    recordingId: "rec-b",
    getCurrentRecordingId: () => "rec-b",
    limit: 100,
    offset: 0,
    fetcher: async () => ({ recording_id: "rec-a", offset: 0 }),
    onSuccess: (page) => applied.push(page),
    onError: () => {},
  });

  assert.equal(ok, false);
  assert.deepEqual(applied, []);
});

test("suppresses stale error after switch while surfacing active error", async () => {
  const guard = createEventsPageGuard();
  let currentId = "rec-a";
  const reqA = deferred();
  const errors = [];

  const pendingA = loadEventsPage({
    guard,
    recordingId: "rec-a",
    getCurrentRecordingId: () => currentId,
    limit: 100,
    offset: 100,
    fetcher: () => reqA.promise,
    onSuccess: () => {},
    onError: (err) => errors.push(err instanceof Error ? err.message : String(err)),
  });

  currentId = "rec-b";
  guard.invalidate();
  reqA.reject(new Error("stale failure"));
  assert.equal(await pendingA, false);
  assert.deepEqual(errors, []);

  const okActive = await loadEventsPage({
    guard,
    recordingId: "rec-b",
    getCurrentRecordingId: () => currentId,
    limit: 100,
    offset: 100,
    fetcher: async () => {
      throw new Error("active failure");
    },
    onSuccess: () => {},
    onError: (err) => errors.push(err instanceof Error ? err.message : String(err)),
  });

  assert.equal(okActive, false);
  assert.deepEqual(errors, ["active failure"]);
});
