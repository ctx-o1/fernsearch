const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const html = fs.readFileSync(path.join(__dirname, "../src/fern/templates/index.html"), "utf8");
const lines = html.split(/\r?\n/);
function functions(context, ...names) {
  for (const name of names) {
    const source = lines.find(line => new RegExp(`^\\s*(async )?function ${name}\\(`).test(line));
    assert.ok(source, `Missing ${name}`);
    vm.runInContext(source, context);
  }
}
function node() {
  return { hidden: false, attributes: {}, dataset: {}, classList: { toggle() {} }, style: { setProperty() {} },
    setAttribute(key, value) { this.attributes[key] = value; } };
}
function harness() {
  const controls = {};
  const el = new Proxy(controls, { get(target, key) { return target[key] ||= node(); } });
  const ctx = vm.createContext({
    el, URLSearchParams, innerWidth: 1200,
    document: { body: { dataset: {} }, documentElement: { dataset: {} } },
    pageUI: { root: node() }, homeTemplates: [[], [], []],
    scopeName: () => "photos", cancel() {}, resetFieldView() {}, resetSelection() {},
    renderTrail() {}, configure() {}, scrollTo() {},
    showEmpty(title, message) { assert.fail(`${title}: ${message}`); },
    toast(message) { assert.fail(message); },
  });
  functions(ctx, "randomFieldView");
  for (const name of ["state", "layouts"]) {
    const declaration = lines.find(line => new RegExp(`^\\s*const ${name}=`).test(line));
    assert.ok(declaration, `Missing ${name}`);
    vm.runInContext(declaration.replace(`const ${name}=`, `globalThis.${name}=`).replace(/\{\{[\s\S]*?\}\}/g, "0"), ctx);
  }
  Object.assign(ctx.state, { loaded: 48, rootId: "photos", directory: "/photos/trips", folders: [] });
  functions(ctx, "scopeQuery", "activeLayout", "isAllResultsLayout", "syncLayout", "pageSize", "currentPageItems",
    "cycleLayout", "frameFolderView", "addAtlasPosition", "fetchAtlasPoints", "loadHomeSample", "loadHome", "toggleAtlas");
  ctx.setMode = mode => { ctx.state.mode = mode; ctx.syncLayout(); };
  ctx.renderInitial = () => { ctx.state.displayItems = ctx.currentPageItems(); };
  return ctx;
}
const response = data => ({ ok: true, json: async () => data });

test("random home requests its folder and subfolder without building Atlas", async () => {
  const ctx = harness();
  const sample = [{ path: "/photos/trips/z.jpg" }, { path: "/photos/trips/a.jpg" }];
  const requests = [];
  ctx.fetch = async input => {
    const url = new URL(input, "http://localhost");
    requests.push(url.pathname);
    assert.equal(url.pathname, "/api/random");
    assert.equal(url.searchParams.get("count"), "48");
    assert.equal(url.searchParams.get("root_id"), "photos");
    assert.equal(url.searchParams.get("directory"), "/photos/trips");
    return response({ images: sample });
  };

  await ctx.loadHome();

  assert.deepEqual(requests, ["/api/random"]);
  assert.equal(ctx.state.homeLayout, "composition");
  assert.equal(ctx.state.searchLayout, "composition");
  assert.equal(ctx.state.atlasActive, false);
  assert.equal(ctx.state.items, sample);
  assert.equal(ctx.state.homeItems, sample);
  assert.deepEqual(Array.from(ctx.state.displayItems), sample);
  assert.equal(ctx.state.atlasMap.size, 0);
});

test("Home Atlas loads every page and returning to images retains the random selection and layout", async () => {
  const ctx = harness();
  const sample = [{ path: "/photos/trips/sample.jpg" }];
  const first = { path: "/photos/trips/first.jpg", position: [0, 0, 0], cluster: 0 };
  const second = { path: "/photos/trips/second.jpg", position: [1, 0, 0], cluster: 1 };
  Object.assign(ctx.state, { homeItems: sample, items: sample, homeLayout: "fixed-grid" });
  const offsets = [];
  ctx.fetch = async input => {
    const url = new URL(input, "http://localhost");
    assert.equal(url.pathname, "/api/atlas");
    assert.equal(url.searchParams.get("root_id"), "photos");
    assert.equal(url.searchParams.get("directory"), "/photos/trips");
    const offset = url.searchParams.get("offset");
    offsets.push(offset);
    return response({ points: [offset === "0" ? first : second], next_offset: offset === "0" ? 1 : null });
  };

  await ctx.toggleAtlas();
  assert.equal(ctx.activeLayout(), "field");
  assert.deepEqual(Array.from(ctx.state.items), [first, second]);
  await ctx.toggleAtlas();

  assert.equal(ctx.activeLayout(), "fixed-grid");
  assert.equal(ctx.state.items, sample);
  assert.equal(ctx.state.homeItems, sample);
  assert.equal(ctx.state.homeLayout, "fixed-grid");
  assert.deepEqual(offsets, ["0", "1"]);
  await ctx.toggleAtlas();
  assert.deepEqual(Array.from(ctx.state.items), [first, second]);
  assert.deepEqual(offsets, ["0", "1"], "Reopening the same Atlas should reuse its loaded points");
});

for (const mode of ["text", "image"]) {
  test(`${mode} search Atlas preserves the search session while attaching root-scoped coordinates`, async () => {
    const ctx = harness();
    const results = Array.from({ length: 30 }, (_, index) => ({ path: `/photos/result-${index}.jpg`, score: 1 - index / 40, rerank_score: 30 - index }));
    const anchor = mode === "image" ? { path: "/reference.jpg", _anchor: true } : null;
    const trail = [{ label: "earlier reference" }];
    Object.assign(ctx.state, { mode, items: results, query: mode === "text" ? "sunlit windows" : "", anchor,
      anchorObjectUrl: mode === "image" ? "blob:reference" : "", trail, page: 1, searchLayout: "fixed-grid" });
    const query = ctx.state.query;
    ctx.el.input.value = query;
    const requests = [];
    ctx.fetch = async input => {
      const url = new URL(input, "http://localhost");
      requests.push(url.pathname);
      assert.equal(url.pathname, "/api/atlas");
      assert.equal(url.searchParams.get("root_id"), "photos");
      assert.equal(url.searchParams.has("directory"), false, "Search continues to cover the selected root");
      return response({ points: [...results].reverse().map((item, index) => ({ path: item.path, position: [index, 0, 0], cluster: index % 2 })), next_offset: null });
    };

    await ctx.toggleAtlas();

    assert.deepEqual(Array.from(ctx.state.items, item => item.path), results.map(item => item.path));
    assert.deepEqual(Array.from(ctx.state.items, item => [item.score, item.rerank_score]), results.map(item => [item.score, item.rerank_score]));
    assert.ok(ctx.state.items.every(item => item.position?.length === 3));
    assert.equal(ctx.state.displayItems.length, results.length + (anchor ? 1 : 0));
    await ctx.toggleAtlas();
    assert.equal(ctx.state.mode, mode);
    assert.equal(ctx.state.query, query);
    assert.equal(ctx.el.input.value, query);
    assert.equal(ctx.state.anchor, anchor);
    assert.equal(ctx.state.anchorObjectUrl, mode === "image" ? "blob:reference" : "");
    assert.equal(ctx.state.trail, trail);
    assert.equal(ctx.state.page, 1);
    assert.equal(ctx.state.displayItems[anchor ? 1 : 0].path, results[anchor ? 23 : 24].path);
    assert.equal(ctx.state.searchLayout, "fixed-grid");
    assert.equal(ctx.state.rootId, "photos");
    assert.equal(ctx.state.directory, "/photos/trips");
    assert.deepEqual(requests, ["/api/atlas"]);
  });
}

test("an Atlas response arriving after returning to images cannot replace the random sample", async () => {
  const ctx = harness();
  const sample = [{ path: "/photos/trips/sample.jpg" }];
  Object.assign(ctx.state, { homeItems: sample, items: sample });
  let finish;
  ctx.fetch = () => new Promise(resolve => { finish = resolve; });
  const loading = ctx.toggleAtlas();
  assert.equal(ctx.state.atlasActive, true);
  await ctx.toggleAtlas();
  finish(response({ points: [{ path: "/photos/trips/late.jpg", position: [0, 0, 0] }], next_offset: null }));
  await loading;

  assert.equal(ctx.state.atlasActive, false);
  assert.equal(ctx.state.items, sample);
  assert.deepEqual(Array.from(ctx.state.displayItems), sample);
  assert.equal(ctx.state.homeAtlasReady, false);
  assert.equal(ctx.state.atlasMap.size, 0);
});

test("gallery layout cycling stays separate from the Atlas toggle", () => {
  const ctx = harness();
  for (const mode of ["home", "text", "image"]) {
    ctx.state.mode = mode;
    const key = mode === "home" ? "homeLayout" : "searchLayout";
    ctx.state[key] = "composition";
    for (const expected of ["fixed-grid", "composition", "fixed-grid", "composition"]) {
      ctx.cycleLayout();
      assert.equal(ctx.activeLayout(), expected);
      assert.equal(ctx.state.atlasActive, false);
    }
    ctx.state.atlasActive = true;
    ctx.cycleLayout();
    assert.equal(ctx.state[key], "composition", "Layout shortcuts should leave the underlying gallery unchanged in Atlas");
    assert.equal(ctx.activeLayout(), "field");
    ctx.state.atlasActive = false;
  }
});

test("entering Duplicate review cancels search and rejects a delayed Atlas response", async () => {
  const ctx = harness();
  const sample = [{ path: "/photos/trips/sample.jpg" }];
  Object.assign(ctx.state, { homeItems: sample, items: sample });
  let finishAtlas, aborted = false;
  ctx.state.controller = { abort() { aborted = true; } };
  ctx.closeDrawer = () => {};
  ctx.renderDuplicates = () => {};
  ctx.el.threshold.value = ".97";
  ctx.fetch = input => input.startsWith("/api/atlas")
    ? new Promise(resolve => { finishAtlas = resolve; })
    : Promise.resolve(response({ groups: [], total_groups: 0 }));
  functions(ctx, "cancel", "showDuplicates");

  const loading = ctx.toggleAtlas();
  const previousToken = ctx.state.token;
  await ctx.showDuplicates();
  finishAtlas(response({ points: [{ path: "/photos/trips/late.jpg", position: [0, 0, 0] }], next_offset: null }));
  await loading;

  assert.equal(aborted, true);
  assert.equal(ctx.state.controller, null);
  assert.equal(ctx.state.token, previousToken + 1);
  assert.equal(ctx.state.mode, "duplicates");
  assert.equal(ctx.state.items, sample);
  assert.equal(ctx.state.homeAtlasReady, false);
  assert.equal(ctx.state.atlasMap.size, 0);
});

for (const [name, payload, removed] of [
  ["successful deletion", { deleted: 2, failed: [] }, ["one.jpg", "two.jpg"]],
  ["partial disk failure", { deleted: 1, failed: [{ path: "two.jpg", error: "Permission denied" }] }, ["one.jpg"]],
  ["index cleanup failure after source removal", { deleted: 2, failed: [{ path: "two.jpg", error: "Source removed; index cleanup failed" }] }, ["one.jpg", "two.jpg"]],
  ["complete disk failure", { deleted: 0, failed: [{ path: "one.jpg", error: "Permission denied" }, { path: "two.jpg", error: "Permission denied" }] }, []],
]) {
  test(`${name} keeps the gallery and both home caches consistent`, async () => {
    const ctx = harness();
    const items = ["one.jpg", "two.jpg", "keep.jpg"].map(path => ({ path }));
    Object.assign(ctx.state, { items: [...items], homeItems: [...items], homeAtlasItems: [...items], homeAtlasReady: true,
      selected: new Set(["one.jpg", "two.jpg"]), atlasMap: new Map(items.map(item => [item.path, {}])) });
    ctx.el.del.dataset.armed = "true";
    ctx.updateStatusUI = () => {};
    ctx.toast = () => {};
    ctx.fetch = async (input, options) => {
      assert.equal(input, "/delete");
      assert.deepEqual(JSON.parse(options.body).paths, ["one.jpg", "two.jpg"]);
      return response(payload);
    };
    functions(ctx, "resetSelection", "deleteSelected");

    await ctx.deleteSelected();

    const remaining = items.filter(item => !removed.includes(item.path)).map(item => item.path);
    for (const key of ["items", "homeItems", "homeAtlasItems"]) {
      assert.deepEqual(Array.from(ctx.state[key], item => item.path), remaining, `${key} must retain failed files and remove deleted files`);
    }
    assert.deepEqual(Array.from(ctx.state.atlasMap.keys()), remaining);
    assert.equal(ctx.state.homeAtlasReady, removed.length === 0);
    assert.equal(ctx.state.loaded, 48 - payload.deleted);
  });
}

test("a rejected deletion leaves selected files and home caches untouched", async () => {
  const ctx = harness();
  const items = [{ path: "keep.jpg" }];
  Object.assign(ctx.state, { items, homeItems: items, homeAtlasItems: items, homeAtlasReady: true, selected: new Set(["keep.jpg"]) });
  ctx.el.del.dataset.armed = "true";
  const messages = [];
  ctx.toast = message => messages.push(message);
  ctx.fetch = async () => ({ ok: false, json: async () => ({ detail: "A library update is running" }) });
  functions(ctx, "deleteSelected");

  await ctx.deleteSelected();

  for (const key of ["items", "homeItems", "homeAtlasItems"]) assert.equal(ctx.state[key], items);
  assert.equal(ctx.state.homeAtlasReady, true);
  assert.equal(ctx.state.selected.has("keep.jpg"), true);
  assert.equal(ctx.state.loaded, 48);
  assert.equal(ctx.el.del.disabled, false);
  assert.deepEqual(messages, ["A library update is running"]);
});

test("folder controls can stay in Library while Browse closes it, and scope survives status refresh", () => {
  const ctx = harness();
  let closes = 0, reloads = 0;
  ctx.closeDrawer = () => { closes++; };
  ctx.loadHome = () => { reloads++; };
  ctx.field = { inertia: { x: 0, y: 0 }, frame: 0 };
  ctx.folderUI = Object.fromEntries(["label", "searchLabel", "root", "directory", "directoryWrap", "all"].map(key => [key, node()]));
  Object.assign(ctx.state, { folders: [{ id: "photos", path: "/photos" }], modelReady: true });
  functions(ctx, "selectedFolder", "basename", "directoryName", "scopeName", "updateScopeUI", "selectScope", "updateStatusUI");
  ctx.renderFolderScopes = () => ctx.updateScopeUI();

  ctx.selectScope("photos", "", true);
  ctx.selectScope("photos", "/photos/trips", true);
  assert.equal(closes, 0);
  assert.equal(ctx.el.input.placeholder, "Search in photos");
  assert.equal(ctx.el.input.attributes["aria-label"], "Search in photos (whole folder)");
  ctx.updateStatusUI();
  assert.equal(ctx.el.input.placeholder, "Search in photos");
  ctx.selectScope("photos", "");
  assert.equal(closes, 1);
  ctx.selectScope("", "", true);
  assert.equal(ctx.el.input.placeholder, "Search images");
  assert.equal(closes, 1);
  assert.equal(reloads, 4);
});
