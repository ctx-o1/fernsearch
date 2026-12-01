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
function node(tagName = "div") {
  const children = [];
  const classes = new Set();
  const styles = {};
  const listeners = {};
  return {
    tagName: tagName.toUpperCase(),
    hidden: false,
    disabled: false,
    attributes: {},
    dataset: {},
    children,
    classList: {
      add(...names) { names.forEach(name => classes.add(name)); },
      remove(...names) { names.forEach(name => classes.delete(name)); },
      toggle(name, force) {
        if (force === undefined) classes.has(name) ? classes.delete(name) : classes.add(name);
        else if (force) classes.add(name);
        else classes.delete(name);
      },
      contains(name) { return classes.has(name); },
    },
    style: {
      setProperty(key, value) { styles[key] = value; },
      getPropertyValue(key) { return styles[key] || ""; },
      removeProperty(key) { delete styles[key]; },
    },
    setAttribute(key, value) { this.attributes[key] = value; },
    append(...items) {
      for (const item of items) {
        if (item?.isFragment) children.push(...item.children);
        else if (item) children.push(item);
      }
    },
    replaceChildren(...items) {
      children.length = 0;
      this.append(...items);
    },
    addEventListener(type, fn) {
      (listeners[type] ||= []).push(fn);
    },
    dispatch(type, event = {}) {
      for (const fn of listeners[type] || []) fn(event);
    },
  };
}
function harness() {
  const controls = {};
  const el = new Proxy(controls, { get(target, key) { return target[key] ||= node(); } });
  const ctx = vm.createContext({
    el, URLSearchParams, innerWidth: 1200,
    document: {
      body: { dataset: {} },
      documentElement: { dataset: {} },
      createElement: tag => node(tag),
      createDocumentFragment: () => ({ isFragment: true, children: [], append(...items) { this.children.push(...items); } }),
    },
    pageUI: { root: node(), prev: node(), next: node(), count: node() },
    fieldUI: { viewport: node(), canvas: node() },
    field: { frame: 0, drag: null, inertia: { x: 0, y: 0 } },
    homeTemplates: [[[1, 1, 2, 2]], [[1, 2, 2, 2]], [[1, 1, 3, 2]]],
    textSlots: [[5, 2, 4, 4]],
    imageSlots: [[5, 2, 4, 4]],
    scopeName: () => "photos", cancel() {}, resetFieldView() {}, resetSelection() {},
    renderTrail() {}, configure() {}, scrollTo() {},
    showEmpty(title, message) { assert.fail(`${title}: ${message}`); },
    toast(message) { assert.fail(message); },
  });
  functions(ctx, "randomFieldView");
  for (const name of ["state", "layouts", "gridLazy"]) {
    const declaration = lines.find(line => new RegExp(`^\\s*const ${name}=`).test(line));
    assert.ok(declaration, `Missing ${name}`);
    vm.runInContext(declaration.replace(`const ${name}=`, `globalThis.${name}=`).replace(/\{\{[\s\S]*?\}\}/g, "0"), ctx);
  }
  Object.assign(ctx.state, { loaded: 48, rootId: "photos", directory: "/photos/trips", folders: [] });
  functions(ctx, "scopeQuery", "activeLayout", "isScrollableGrid", "isAllResultsLayout", "syncLayout", "pageSize", "currentPageItems",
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
    assert.equal(ctx.state.displayItems.length, results.length + (anchor ? 1 : 0));
    if (anchor) assert.equal(ctx.state.displayItems[0], anchor);
    assert.equal(ctx.state.displayItems[anchor ? 1 : 0].path, results[0].path);
    assert.equal(ctx.state.displayItems[ctx.state.displayItems.length - 1].path, results[results.length - 1].path);
    assert.equal(ctx.state.searchLayout, "fixed-grid");
    assert.equal(ctx.state.rootId, "photos");
    assert.equal(ctx.state.directory, "/photos/trips");
    assert.deepEqual(requests, ["/api/atlas"]);
  });

  test(`${mode} composition search Atlas preserves page pagination across toggle`, async () => {
    const ctx = harness();
    const results = Array.from({ length: 30 }, (_, index) => ({ path: `/photos/result-${index}.jpg`, score: 1 - index / 40 }));
    const anchor = mode === "image" ? { path: "/reference.jpg", _anchor: true } : null;
    Object.assign(ctx.state, { mode, items: results, query: mode === "text" ? "sunlit windows" : "", anchor,
      page: 1, searchLayout: "composition" });
    ctx.fetch = async () => response({
      points: results.map((item, index) => ({ path: item.path, position: [index, 0, 0], cluster: 0 })),
      next_offset: null,
    });

    await ctx.toggleAtlas();
    assert.equal(ctx.activeLayout(), "field");
    assert.equal(ctx.state.displayItems.length, results.length + (anchor ? 1 : 0));

    await ctx.toggleAtlas();
    assert.equal(ctx.activeLayout(), "composition");
    assert.equal(ctx.state.page, 1);
    assert.equal(ctx.state.displayItems.length, anchor ? 9 : 12);
    if (anchor) assert.equal(ctx.state.displayItems[0], anchor);
    assert.equal(ctx.state.displayItems[anchor ? 1 : 0].path, results[anchor ? 8 : 12].path);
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

test("home in fixed-grid stays bounded on desktop and mobile", () => {
  const ctx = harness();
  const sample = Array.from({ length: 48 }, (_, index) => ({ path: `/photos/home-${index}.jpg` }));
  Object.assign(ctx.state, { mode: "home", homeLayout: "fixed-grid", items: sample, homeItems: sample });
  functions(ctx, "updatePager");

  ctx.innerWidth = 1200;
  assert.equal(ctx.isScrollableGrid(), false);
  assert.equal(ctx.isAllResultsLayout(), false);
  const desktopItems = ctx.currentPageItems();
  assert.equal(desktopItems.length, 24);
  assert.equal(desktopItems[0].path, sample[0].path);
  assert.equal(desktopItems[23].path, sample[23].path);
  ctx.updatePager();
  assert.equal(ctx.pageUI.root.hidden, true);

  ctx.innerWidth = 600;
  assert.equal(ctx.isScrollableGrid(), false);
  assert.equal(ctx.isAllResultsLayout(), false);
  const mobileItems = ctx.currentPageItems();
  assert.equal(mobileItems.length, 8);
  assert.equal(mobileItems[0].path, sample[0].path);
  assert.equal(mobileItems[7].path, sample[7].path);
});

test("search in fixed-grid removes pagination and exposes all results while composition paginates", () => {
  const ctx = harness();
  functions(ctx, "updatePager", "changePage");
  const results = Array.from({ length: 100 }, (_, index) => ({ path: `/photos/search-${index}.jpg` }));

  for (const mode of ["text", "image"]) {
    const anchor = mode === "image" ? { path: "/reference.jpg", _anchor: true } : null;
    Object.assign(ctx.state, { mode, items: results, anchor, page: 0, searchLayout: "fixed-grid", atlasActive: false });

    assert.equal(ctx.isScrollableGrid(), true);
    assert.equal(ctx.isAllResultsLayout(), true);
    const gridItems = ctx.currentPageItems();
    assert.equal(gridItems.length, results.length + (anchor ? 1 : 0));
    if (anchor) assert.equal(gridItems[0], anchor);
    assert.equal(gridItems[anchor ? 1 : 0].path, results[0].path);
    assert.equal(gridItems[gridItems.length - 1].path, results[99].path);

    ctx.pageUI.root.hidden = false;
    ctx.updatePager();
    assert.equal(ctx.pageUI.root.hidden, true);
    ctx.changePage(1);
    assert.equal(ctx.state.page, 0);

    ctx.state.searchLayout = "composition";
    assert.equal(ctx.isScrollableGrid(), false);
    assert.equal(ctx.isAllResultsLayout(), false);
    ctx.updatePager();
    assert.equal(ctx.pageUI.root.hidden, false);
    assert.equal(ctx.pageUI.count.textContent, mode === "text" ? "01 / 09" : "01 / 13");
    assert.equal(ctx.pageUI.prev.disabled, true);
    assert.equal(ctx.pageUI.next.disabled, false);

    ctx.changePage(1);
    assert.equal(ctx.state.page, 1);
    assert.equal(ctx.state.displayItems[anchor ? 1 : 0].path, results[anchor ? 8 : 12].path);
  }
});

test("scrollable search grid lazy-loads batches via IntersectionObserver and falls back when unavailable", () => {
  const ctx = harness();
  const items = Array.from({ length: 90 }, (_, index) => ({
    path: `/photos/batch-${index}.jpg`,
    thumbnail_url: `/api/thumbnail?path=batch-${index}.jpg`,
    asset_url: `/api/image?path=batch-${index}.jpg`,
    media_kind: "image",
  }));
  const observers = [];
  class MockIntersectionObserver {
    constructor(callback, options) {
      this.callback = callback;
      this.options = options;
      this.observed = [];
      this.unobserved = [];
      this.disconnected = false;
      observers.push(this);
    }
    observe(target) { this.observed.push(target); }
    unobserve(target) { this.unobserved.push(target); }
    disconnect() { this.disconnected = true; }
  }
  ctx.IntersectionObserver = MockIntersectionObserver;
  Object.assign(ctx.state, { mode: "text", searchLayout: "fixed-grid", items, atlasActive: false });
  functions(ctx, "basename", "source", "aspectRatio", "placeCard", "cardFor", "updatePager",
    "stopGridLazy", "appendGridBatch", "observeGridLazy", "renderInitial");

  ctx.renderInitial();
  assert.equal(ctx.el.gallery.children.length, 36);
  assert.equal(ctx.gridLazy.rendered, 36);
  assert.equal(ctx.el.sentry.hidden, false);
  assert.equal(ctx.pageUI.root.hidden, true);
  assert.equal(observers.length, 1);
  const observer = observers[0];
  assert.equal(observer.options.rootMargin, "600px 0px");
  assert.deepEqual(observer.observed, [ctx.el.sentry]);
  assert.equal(observer.disconnected, false);

  observer.callback([{ isIntersecting: false }]);
  assert.equal(ctx.el.gallery.children.length, 36);
  assert.equal(ctx.gridLazy.rendered, 36);

  observer.callback([{ isIntersecting: true }]);
  assert.equal(ctx.el.gallery.children.length, 72);
  assert.equal(ctx.gridLazy.rendered, 72);
  assert.equal(ctx.el.sentry.hidden, false);
  assert.equal(observer.disconnected, false);
  assert.deepEqual(observer.unobserved, [ctx.el.sentry]);
  assert.equal(observer.observed.length, 2);

  observer.callback([{ isIntersecting: true }]);
  assert.equal(ctx.el.gallery.children.length, 90);
  assert.equal(ctx.gridLazy.rendered, 90);
  assert.equal(ctx.el.sentry.hidden, true);
  assert.equal(observer.disconnected, true);
  assert.equal(ctx.gridLazy.observer, null);
  assert.equal(ctx.el.gallery.children[0].dataset.path, items[0].path);
  assert.equal(ctx.el.gallery.children[89].dataset.path, items[89].path);

  // Calling stopGridLazy mid-scroll disconnects an active observer and resets rendered count.
  ctx.renderInitial();
  assert.equal(observers.length, 2);
  assert.equal(ctx.gridLazy.rendered, 36);
  ctx.stopGridLazy();
  assert.equal(observers[1].disconnected, true);
  assert.equal(ctx.gridLazy.observer, null);
  assert.equal(ctx.gridLazy.rendered, 0);
  assert.equal(ctx.el.sentry.hidden, true);

  // Without IntersectionObserver, all 90 items render synchronously to the end.
  ctx.IntersectionObserver = undefined;
  ctx.renderInitial();
  assert.equal(ctx.el.gallery.children.length, 90);
  assert.equal(ctx.gridLazy.rendered, 90);
  assert.equal(ctx.el.sentry.hidden, true);
  assert.equal(ctx.gridLazy.observer, null);
  assert.equal(ctx.el.gallery.children[89].dataset.path, items[89].path);
});

test("cardFor uses thumbnails and lazy loading in scrollable search grid while home fixed-grid stays eager and full-res", () => {
  const ctx = harness();
  functions(ctx, "basename", "source", "aspectRatio", "placeCard", "cardFor");
  const item = {
    path: "/photos/sunlit.jpg",
    thumbnail_url: "/api/thumbnail?path=%2Fphotos%2Fsunlit.jpg",
    asset_url: "/api/image?path=%2Fphotos%2Fsunlit.jpg",
    media_kind: "image",
    width: 1200,
    height: 900,
  };
  const imgOf = card => card.children[0].children[0];

  Object.assign(ctx.state, { mode: "text", searchLayout: "fixed-grid", atlasActive: false });
  const firstSearchCard = ctx.cardFor(item, 0);
  assert.equal(imgOf(firstSearchCard).src, item.thumbnail_url);
  assert.equal(imgOf(firstSearchCard).loading, "eager");
  assert.equal(imgOf(firstSearchCard).fetchPriority, "high");
  assert.equal(firstSearchCard.style.getPropertyValue("--column"), "");
  assert.equal(firstSearchCard.style.getPropertyValue("--row"), "");

  const eleventhSearchCard = ctx.cardFor(item, 11);
  assert.equal(imgOf(eleventhSearchCard).src, item.thumbnail_url);
  assert.equal(imgOf(eleventhSearchCard).loading, "eager");

  const twelfthSearchCard = ctx.cardFor(item, 12);
  assert.equal(imgOf(twelfthSearchCard).src, item.thumbnail_url);
  assert.equal(imgOf(twelfthSearchCard).loading, "lazy");
  assert.equal(twelfthSearchCard.style.getPropertyValue("--column"), "");

  Object.assign(ctx.state, { mode: "image", searchLayout: "fixed-grid", atlasActive: false });
  const imageSearchLazyCard = ctx.cardFor(item, 12);
  assert.equal(imgOf(imageSearchLazyCard).src, item.thumbnail_url);
  assert.equal(imgOf(imageSearchLazyCard).loading, "lazy");

  Object.assign(ctx.state, { mode: "home", homeLayout: "fixed-grid", atlasActive: false });
  const homeEarlyCard = ctx.cardFor(item, 0);
  assert.equal(imgOf(homeEarlyCard).src, item.asset_url);
  assert.equal(imgOf(homeEarlyCard).loading, "eager");
  assert.notEqual(homeEarlyCard.style.getPropertyValue("--column"), "");
  assert.notEqual(homeEarlyCard.style.getPropertyValue("--row"), "");

  const homeLateCard = ctx.cardFor(item, 15);
  assert.equal(imgOf(homeLateCard).src, item.asset_url);
  assert.equal(imgOf(homeLateCard).loading, "eager");
  assert.notEqual(homeLateCard.style.getPropertyValue("--column"), "");
});

test("cardConfidence computes anchor, home filename, text/rerank/image scores, and paginated global ranks", () => {
  const ctx = harness();
  functions(ctx, "basename", "cardConfidence");
  const confidence = (item, index) => ({ ...ctx.cardConfidence(item, index) });

  Object.assign(ctx.state, { mode: "image", searchLayout: "composition", page: 0, atlasActive: false });
  assert.deepEqual(confidence({ path: "/photos/query.jpg", _anchor: true }, 0), { kind: "anchor", label: "query" });

  Object.assign(ctx.state, { mode: "home", homeLayout: "composition" });
  assert.deepEqual(confidence({ path: "/photos/trips/sunlit.jpg", score: 0.9 }, 0), { kind: "file", label: "sunlit.jpg" });

  Object.assign(ctx.state, { mode: "text", searchLayout: "composition", page: 0, atlasActive: false });
  assert.deepEqual(confidence({ path: "/photos/a.jpg", retrieval_score: 0.318 }, 0), {
    kind: "score", value: 0.318, percent: "31.8%", rank: "#01", high: true,
  });
  assert.deepEqual(confidence({ path: "/photos/b.jpg", retrieval_score: 0.214 }, 1), {
    kind: "score", value: 0.214, percent: "21.4%", rank: "#02", high: false,
  });

  assert.deepEqual(confidence({
    path: "/photos/c.jpg", score: 0.21, reranked: true, rerank_score: 0.924, final_rank: 2,
  }, 4), {
    kind: "score", value: 0.924, percent: "92.4%", rank: "#02", high: true,
  });

  Object.assign(ctx.state, { mode: "image", searchLayout: "composition", page: 0, atlasActive: false });
  assert.deepEqual(confidence({ path: "/photos/match.jpg", score: 0.876 }, 1), {
    kind: "score", value: 0.876, percent: "87.6%", rank: "#01", high: true,
  });

  Object.assign(ctx.state, { mode: "text", searchLayout: "composition", page: 1, atlasActive: false });
  ctx.innerWidth = 1200;
  assert.deepEqual(confidence({ path: "/photos/page2.jpg", score: 0.318 }, 0), {
    kind: "score", value: 0.318, percent: "31.8%", rank: "#13", high: true,
  });
});

test("cardFor renders confidence HUD pills for search results, anchors, and home cards", () => {
  const ctx = harness();
  functions(ctx, "basename", "source", "aspectRatio", "placeCard", "cardConfidence", "cardFor");
  const findByClass = (root, cls) => root.children.find(child => child.className === cls);

  Object.assign(ctx.state, { mode: "text", searchLayout: "composition", page: 0, atlasActive: false });
  const highCard = ctx.cardFor({ path: "/photos/sunlit.jpg", score: 0.318 }, 0);
  const highHud = findByClass(highCard, "card-hud");
  assert.ok(highHud);
  assert.equal(highHud.attributes["aria-hidden"], "true");
  assert.equal(findByClass(highHud, "hud-rank")?.textContent, "#01");
  const bar = findByClass(highHud, "hud-bar");
  assert.ok(bar);
  assert.equal(bar.children[0]?.className, "hud-fill");
  assert.equal(findByClass(highHud, "hud-score")?.textContent, "31.8%");
  assert.equal(highCard.style.getPropertyValue("--conf"), "0.318");
  assert.equal(highCard.dataset.confidence, "high");
  assert.equal(findByClass(highCard, "card-open")?.ariaLabel, "Explore from sunlit.jpg (31.8% match)");

  const lowCard = ctx.cardFor({ path: "/photos/dusk.jpg", score: 0.214 }, 1);
  assert.equal(lowCard.style.getPropertyValue("--conf"), "0.214");
  assert.equal(lowCard.dataset.confidence, undefined);
  assert.equal(findByClass(lowCard, "card-open")?.ariaLabel, "Explore from dusk.jpg (21.4% match)");

  Object.assign(ctx.state, { mode: "image", searchLayout: "composition", page: 0, atlasActive: false });
  const anchorCard = ctx.cardFor({ path: "/photos/ref.jpg", _anchor: true }, 0);
  const anchorHud = findByClass(anchorCard, "card-hud");
  assert.ok(anchorHud);
  assert.ok(findByClass(anchorHud, "hud-dot"));
  assert.equal(findByClass(anchorHud, "hud-label")?.textContent, "query");
  assert.equal(anchorCard.style.getPropertyValue("--conf"), "");
  assert.equal(anchorCard.dataset.confidence, undefined);
  assert.equal(findByClass(anchorCard, "card-open")?.ariaLabel, "Open ref.jpg");

  Object.assign(ctx.state, { mode: "home", homeLayout: "composition", atlasActive: false });
  const homeCard = ctx.cardFor({ path: "/photos/trips/lake.jpg", score: 0.9 }, 0);
  const homeHud = findByClass(homeCard, "card-hud");
  assert.ok(homeHud);
  assert.equal(homeHud.children.length, 1);
  assert.equal(findByClass(homeHud, "hud-label")?.textContent, "lake.jpg");
  assert.equal(homeCard.style.getPropertyValue("--conf"), "");
  assert.equal(homeCard.dataset.confidence, undefined);
  assert.equal(findByClass(homeCard, "card-open")?.ariaLabel, "Explore from lake.jpg");
});

test("bindGalleryHover tracks mouse parallax across cards and ignores touch and reduced motion", () => {
  const ctx = harness();
  let reducedMotion = false;
  ctx.matchMedia = query => ({ matches: query === "(prefers-reduced-motion: reduce)" && reducedMotion });
  functions(ctx, "bindGalleryHover");

  const makeCard = rect => {
    const card = node("article");
    card.getBoundingClientRect = () => rect;
    card.closest = selector => (selector === ".card" ? card : null);
    return card;
  };
  const cardA = makeCard({ left: 100, top: 200, width: 200, height: 100 });
  const cardB = makeCard({ left: 320, top: 200, width: 200, height: 100 });
  const innerA = { closest: selector => (selector === ".card" ? cardA : null) };

  ctx.bindGalleryHover();

  ctx.el.gallery.dispatch("pointermove", { pointerType: "mouse", target: innerA, clientX: 250, clientY: 225 });
  assert.equal(cardA.style.getPropertyValue("--hx"), "2.25px");
  assert.equal(cardA.style.getPropertyValue("--hy"), "-1.75px");

  ctx.el.gallery.dispatch("pointermove", { pointerType: "mouse", target: cardB, clientX: 320, clientY: 300 });
  assert.equal(cardA.style.getPropertyValue("--hx"), "");
  assert.equal(cardA.style.getPropertyValue("--hy"), "");
  assert.equal(cardB.style.getPropertyValue("--hx"), "-4.50px");
  assert.equal(cardB.style.getPropertyValue("--hy"), "3.50px");

  ctx.el.gallery.dispatch("pointerleave");
  assert.equal(cardB.style.getPropertyValue("--hx"), "");
  assert.equal(cardB.style.getPropertyValue("--hy"), "");

  ctx.el.gallery.dispatch("pointermove", { pointerType: "touch", target: cardA, clientX: 250, clientY: 225 });
  assert.equal(cardA.style.getPropertyValue("--hx"), "");
  assert.equal(cardA.style.getPropertyValue("--hy"), "");

  reducedMotion = true;
  ctx.el.gallery.dispatch("pointermove", { pointerType: "mouse", target: cardA, clientX: 250, clientY: 225 });
  assert.equal(cardA.style.getPropertyValue("--hx"), "");
  assert.equal(cardA.style.getPropertyValue("--hy"), "");
});

function transitionHarness() {
  const ctx = harness();
  let reducedMotion = false;
  let nextTimerId = 1;
  const timers = new Map();
  ctx.innerWidth = 1200;
  ctx.innerHeight = 800;
  ctx.document.body = node("body");
  ctx.matchMedia = query => ({ matches: query === "(prefers-reduced-motion: reduce)" && reducedMotion });
  ctx.setTimeout = (fn, delay) => {
    const id = nextTimerId++;
    timers.set(id, { fn, delay });
    return id;
  };
  ctx.clearTimeout = id => { timers.delete(id); };
  ctx.stageUI = { root: node("div"), frame: node("figure"), img: node("img"), caption: node("div") };
  const decl = lines.find(line => /^\s*const stageState=/.test(line));
  assert.ok(decl, "Missing stageState");
  vm.runInContext(decl.replace("const stageState=", "globalThis.stageState="), ctx);
  functions(ctx, "aspectRatio", "containedRect", "rectTransform",
    "clearImageTransition", "startImageTransition", "settleImageTransition", "cancel");
  return {
    ctx,
    timers,
    setReducedMotion(value) { reducedMotion = value; },
    flushTimers() {
      for (const [id, entry] of [...timers.entries()]) {
        timers.delete(id);
        entry.fn();
      }
    },
  };
}

test("containedRect and rectTransform compute aspect-fit geometry and FLIP transforms", () => {
  const { ctx } = transitionHarness();

  const portraitInLandscape = ctx.containedRect({ left: 100, top: 50, width: 400, height: 200 }, 0.75);
  assert.deepEqual({ ...portraitInLandscape }, { left: 225, top: 50, width: 150, height: 200 });

  const landscapeInPortrait = ctx.containedRect({ left: 40, top: 20, width: 200, height: 400 }, 2);
  assert.deepEqual({ ...landscapeInPortrait }, { left: 40, top: 170, width: 200, height: 100 });

  const from = { left: 100, top: 50, width: 200, height: 100 };
  const center = { left: 300, top: 250, width: 400, height: 200 };
  assert.equal(ctx.rectTransform(from, center), "translate3d(-300.00px,-250.00px,0) scale(0.5000)");
  assert.equal(ctx.rectTransform(center, center), "translate3d(0.00px,0.00px,0) scale(1.0000)");
});

test("startImageTransition, settleImageTransition, and clearImageTransition drive the zero-delay FLIP lifecycle", () => {
  const { ctx, timers, flushTimers } = transitionHarness();
  let preReflowTransform = "";
  Object.defineProperty(ctx.stageUI.frame, "offsetWidth", {
    get() {
      preReflowTransform = ctx.stageUI.frame.style.transform;
      return 300;
    },
  });

  const originRect = { left: 80, top: 120, width: 240, height: 180 };
  const started = ctx.startImageTransition({
    path: "/photos/sunlit.jpg",
    originRect,
    originRatio: 4 / 3,
    originSrc: "/api/image?path=%2Fphotos%2Fsunlit.jpg",
  });

  assert.equal(started, true);
  assert.equal(ctx.stageState.active, true);
  assert.equal(ctx.stageUI.root.classList.contains("active"), true);
  assert.equal(ctx.document.body.classList.contains("image-transition"), true);
  assert.equal(ctx.stageUI.img.src, "/api/image?path=%2Fphotos%2Fsunlit.jpg");
  const expectedCenter = ctx.containedRect({ left: 370, top: 178, width: 460, height: 416 }, 4 / 3);
  assert.deepEqual({ ...ctx.stageState.center }, { ...expectedCenter });
  assert.equal(ctx.stageUI.frame.style.left, `${expectedCenter.left}px`);
  assert.equal(ctx.stageUI.frame.style.top, `${expectedCenter.top}px`);
  assert.equal(ctx.stageUI.frame.style.width, `${expectedCenter.width}px`);
  assert.equal(ctx.stageUI.frame.style.height, `${expectedCenter.height}px`);
  assert.equal(preReflowTransform, ctx.rectTransform(ctx.containedRect(originRect, 4 / 3), expectedCenter));
  assert.equal(ctx.stageUI.frame.style.transform, "translate3d(0,0,0) scale(1)");

  // Settle into a rendered .card.anchor in gallery mode.
  ctx.state.mode = "image";
  ctx.state.searchLayout = "composition";
  ctx.state.atlasActive = false;
  ctx.state.token = 7;
  const anchorRect = { left: 420, top: 160, width: 360, height: 270 };
  const anchorMedia = node("div");
  anchorMedia.getBoundingClientRect = () => anchorRect;
  const anchorCard = node("article");
  anchorCard.querySelector = selector => (selector === ".card-media" ? anchorMedia : null);
  ctx.el.gallery.querySelector = selector => (selector === ".card.anchor" ? anchorCard : null);

  // Stale token must be ignored.
  ctx.settleImageTransition(6);
  assert.equal(ctx.stageUI.root.classList.contains("active"), true);
  assert.equal(ctx.stageUI.root.classList.contains("settling"), false);

  ctx.settleImageTransition(7);
  assert.equal(ctx.document.body.classList.contains("image-transition"), false);
  assert.equal(ctx.stageUI.root.classList.contains("active"), false);
  assert.equal(ctx.stageUI.root.classList.contains("settling"), true);
  assert.equal(ctx.el.gallery.classList.contains("revealing"), true);
  assert.equal(anchorCard.classList.contains("anchor-handoff"), true);
  assert.equal(ctx.stageUI.frame.style.transform, ctx.rectTransform(ctx.containedRect(anchorRect, 4 / 3), expectedCenter));
  assert.equal(timers.size, 2);

  flushTimers();
  assert.equal(anchorCard.classList.contains("anchor-handoff"), false);
  assert.equal(ctx.stageUI.root.classList.contains("settling"), false);
  assert.equal(ctx.stageUI.root.classList.contains("active"), false);
  assert.equal(ctx.el.gallery.classList.contains("revealing"), false);
  assert.equal(ctx.stageState.active, false);
  assert.equal(ctx.stageState.handoff, null);
  assert.equal(ctx.stageUI.frame.style.transform, "");
  assert.equal(ctx.stageUI.frame.style.transition, "");
  assert.equal(ctx.stageUI.frame.style.opacity, "");
});

test("startImageTransition respects prefers-reduced-motion and cancel cleans up active transitions", () => {
  const { ctx, timers, setReducedMotion } = transitionHarness();

  setReducedMotion(true);
  const reduced = ctx.startImageTransition({
    path: "/photos/sunlit.jpg",
    originRect: { left: 80, top: 120, width: 240, height: 180 },
    originRatio: 4 / 3,
    originSrc: "/api/image?path=%2Fphotos%2Fsunlit.jpg",
  });
  assert.equal(reduced, false);
  assert.equal(ctx.stageUI.root.classList.contains("active"), false);
  assert.equal(ctx.document.body.classList.contains("image-transition"), false);
  assert.equal(ctx.stageState.active, false);

  setReducedMotion(false);
  let aborted = false;
  ctx.state.controller = { abort() { aborted = true; } };
  assert.equal(ctx.startImageTransition({
    path: "/photos/sunlit.jpg",
    originRect: { left: 80, top: 120, width: 240, height: 180 },
    originRatio: 4 / 3,
    originSrc: "/api/image?path=%2Fphotos%2Fsunlit.jpg",
  }), true);
  assert.equal(ctx.stageUI.root.classList.contains("active"), true);
  assert.equal(ctx.document.body.classList.contains("image-transition"), true);

  ctx.cancel();
  assert.equal(aborted, true);
  assert.equal(ctx.state.controller, null);
  assert.equal(ctx.stageUI.root.classList.contains("active"), false);
  assert.equal(ctx.stageUI.root.classList.contains("settling"), false);
  assert.equal(ctx.document.body.classList.contains("image-transition"), false);
  assert.equal(ctx.stageState.active, false);

  // Cancelling mid-settle also removes settling/revealing/anchor-handoff and clears pending timers.
  assert.equal(ctx.startImageTransition({
    path: "/photos/sunlit.jpg",
    originRect: { left: 80, top: 120, width: 240, height: 180 },
    originRatio: 4 / 3,
    originSrc: "/api/image?path=%2Fphotos%2Fsunlit.jpg",
  }), true);
  ctx.state.mode = "image";
  ctx.state.token = 3;
  const anchorMedia = node("div");
  anchorMedia.getBoundingClientRect = () => ({ left: 400, top: 150, width: 300, height: 225 });
  const anchorCard = node("article");
  anchorCard.querySelector = selector => (selector === ".card-media" ? anchorMedia : null);
  ctx.el.gallery.querySelector = selector => (selector === ".card.anchor" ? anchorCard : null);
  ctx.settleImageTransition(3);
  assert.equal(timers.size, 2);

  ctx.cancel();
  assert.equal(timers.size, 0);
  assert.equal(ctx.stageUI.root.classList.contains("active"), false);
  assert.equal(ctx.stageUI.root.classList.contains("settling"), false);
  assert.equal(ctx.el.gallery.classList.contains("revealing"), false);
  assert.equal(anchorCard.classList.contains("anchor-handoff"), false);
  assert.equal(ctx.document.body.classList.contains("image-transition"), false);
  assert.equal(ctx.stageState.active, false);
});

test("activateItem extracts origin geometry and source from a clicked gallery card for searchImage", () => {
  const ctx = harness();
  ctx.state.modelReady = true;
  ctx.state.mode = "home";
  const calls = [];
  ctx.searchImage = options => calls.push(options);
  ctx.openLightbox = () => assert.fail("normal click should start image search, not open lightbox");
  functions(ctx, "source", "activateItem");

  const rect = { left: 140, top: 90, width: 260, height: 195 };
  const media = node("div");
  media.getBoundingClientRect = () => rect;
  const img = { naturalWidth: 1600, naturalHeight: 1200, currentSrc: "/api/image?path=%2Fphotos%2Fsunlit.jpg", src: "/api/thumbnail?path=%2Fphotos%2Fsunlit.jpg" };
  const card = node("article");
  card.dataset.ratio = "1.5";
  card.querySelector = selector => (selector === ".card-media" ? media : selector === "img" ? img : null);
  const button = { closest: selector => (selector === ".card" ? card : null) };
  const item = { path: "/photos/sunlit.jpg", thumbnail_url: "/api/thumbnail?path=%2Fphotos%2Fsunlit.jpg" };

  ctx.activateItem(item, 0, { currentTarget: button });

  assert.equal(calls.length, 1);
  assert.deepEqual({ ...calls[0] }, {
    path: item.path,
    src: item.thumbnail_url,
    originRect: rect,
    originRatio: 1600 / 1200,
    originSrc: "/api/image?path=%2Fphotos%2Fsunlit.jpg",
  });

  // Falls back to card.dataset.ratio and img.src when natural dimensions/currentSrc are unavailable.
  img.naturalWidth = 0;
  img.naturalHeight = 0;
  img.currentSrc = "";
  ctx.activateItem(item, 0, { currentTarget: button });

  assert.equal(calls.length, 2);
  assert.deepEqual({ ...calls[1] }, {
    path: item.path,
    src: item.thumbnail_url,
    originRect: rect,
    originRatio: 1.5,
    originSrc: "/api/thumbnail?path=%2Fphotos%2Fsunlit.jpg",
  });
});
