const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const html = fs.readFileSync(path.join(__dirname, "../src/fern/templates/index.html"), "utf8");
function scriptFunction(name) {
  const line = html.split(/\r?\n/).find(line => new RegExp(`^\\s*(async )?function ${name}\\(`).test(line));
  assert.ok(line, `Missing function ${name}`);
  return line;
}
function harness() {
  const controls = {};
  const el = new Proxy(controls, { get(target, key) {
    return target[key] ||= { classList: { toggle() {} }, style: { setProperty() {} } };
  } });
  const context = vm.createContext({
    state: { modelReady: false, modelError: null, loaded: 12, model: "clip", items: [{}], progress: {}, displayItems: [{ path: "one.jpg" }] },
    el, toast() {}, closeDrawer() {}, loadHome() {},
  });
  vm.runInContext(["requireModel", "updateStatusUI", "getStatus", "searchText", "searchImage", "startIndex", "activateItem"].map(scriptFunction).join("\n"), context);
  return context;
}

test("template JavaScript compiles", () => {
  const script = html.match(/<script>([\s\S]*?)<\/script>/)[1].replace(/\{\{[\s\S]*?\}\}/g, "0");
  assert.doesNotThrow(() => new vm.Script(script));
});

test("atlas zoom moves the camera into the embedding cloud", () => {
  const context = vm.createContext({});
  vm.runInContext(scriptFunction("fieldCameraDepth"), context);
  assert.equal(context.fieldCameraDepth(1), 3.2);
  assert.equal(context.fieldCameraDepth(4), 0.8);
  assert.ok(context.fieldCameraDepth(4.8) > 0.6);
});

test("atlas starts zoomed in with a random safe orientation", () => {
  const context = vm.createContext({});
  vm.runInContext("Math.random = () => 0.75", context);
  vm.runInContext(scriptFunction("randomFieldView"), context);
  const view = context.randomFieldView();
  assert.equal(view.zoom, 1.75);
  assert.equal(view.yaw, Math.PI / 2);
  assert.ok(view.pitch > 0 && view.pitch < 1.15);
});

test("status enables search only after the model is ready and exposes failure", async () => {
  const ctx = harness();
  for (const status of [
    { model_ready: false },
    { model_ready: true },
    { model_ready: false, model_error: "Model download failed" },
  ]) {
    ctx.fetch = async () => ({ ok: true, json: async () => ({ loaded: 12, ...status }) });
    await ctx.getStatus();
    assert.equal(ctx.state.modelReady, status.model_ready);
    for (const key of ["input", "upload", "file", "index", "reindex"]) {
      assert.equal(ctx.el[key].disabled, !status.model_ready);
    }
    assert.equal(ctx.el.modelStatus.hidden, status.model_ready);
  }
  assert.match(ctx.el.modelStatus.textContent, /Model download failed/);
});

test("model-dependent actions leave the gallery untouched while loading", async () => {
  const ctx = harness();
  ctx.fetch = () => assert.fail("Loading model must not issue a search or indexing request");
  await ctx.searchText("trees");
  await ctx.searchImage({ path: "one.jpg" });
  await ctx.startIndex(false);
  let preview;
  ctx.openLightbox = (index, items) => { preview = { index, items }; };
  ctx.activateItem(ctx.state.displayItems[0], 0, {});
  assert.equal(preview.items, ctx.state.displayItems);
  assert.equal(preview.index, 0);
  assert.equal(ctx.state.items.length, 1);
});

test("startup loads gallery without awaiting status and polls model plus indexing", async () => {
  const calls = [];
  const ctx = vm.createContext({
    state: { indexing: false, modelReady: false, modelError: null },
    initTheme() {}, bind() {}, updateStatusUI() {}, addEventListener() {},
    pageUI: { prev: { addEventListener() {} }, next: { addEventListener() {} } },
    loadHome() { calls.push("gallery"); },
    getStatus() { calls.push("status"); return new Promise(() => {}); },
    setInterval(callback) { ctx.poll = callback; },
  });
  vm.runInContext(scriptFunction("init"), ctx);
  await ctx.init();
  assert.deepEqual(calls, ["gallery", "status"]);
  ctx.poll();
  assert.equal(calls.length, 3);
  ctx.state.modelReady = true;
  ctx.poll();
  assert.equal(calls.length, 3);
  ctx.state.indexing = true;
  ctx.poll();
  assert.equal(calls.length, 4);
  ctx.state.indexing = false;
  ctx.state.modelReady = false;
  ctx.state.modelError = "failed";
  ctx.poll();
  assert.equal(calls.length, 4);
});

test("model loading toggles body classes and triggers ready focus-lock flash once ready", async () => {
  const ctx = harness();
  const classes = new Set(["model-loading"]);
  let flashCleared = false;
  ctx.document = {
    body: {
      offsetWidth: 0,
      classList: {
        contains: name => classes.has(name),
        add: name => classes.add(name),
        remove: name => classes.delete(name),
        toggle: (name, force) => (force ? classes.add(name) : classes.delete(name)),
      },
    },
  };
  ctx.setTimeout = fn => { ctx.clearFlash = () => { fn(); flashCleared = true; }; return 1; };
  ctx.clearTimeout = () => {};

  ctx.fetch = async () => ({ ok: true, json: async () => ({ loaded: 12, model_ready: false }) });
  await ctx.getStatus();
  assert.equal(classes.has("model-loading"), true);
  assert.equal(classes.has("model-ready-flash"), false);
  assert.equal(ctx.el.modelStatus.hidden, false);

  ctx.fetch = async () => ({ ok: true, json: async () => ({ loaded: 12, model_ready: true }) });
  await ctx.getStatus();
  assert.equal(classes.has("model-loading"), false);
  assert.equal(classes.has("model-ready-flash"), true);
  assert.equal(ctx.el.modelStatus.hidden, true);

  ctx.clearFlash();
  assert.equal(flashCleared, true);
  assert.equal(classes.has("model-ready-flash"), false);
});

test("atlas buildFieldScene builds mutual ambient edges and updates unboxed meta readout", () => {
  const ctx = vm.createContext({
    state: {
      mode: "home",
      atlasMap: new Map(),
      atlasClusters: [{ id: 0, label: "region 01", representative: "a.jpg" }],
    },
    field: { scene: [], byPath: new Map(), reps: new Set(), ambientEdges: [], clusters: [], pinned: 0 },
    fieldUI: { metaText: { textContent: "" }, metaActions: { hidden: true } },
  });
  vm.runInContext(
    ["basename", "shortFieldText", "fieldHash", "atlasPosition", "fieldResultRank", "fieldResultScore", "buildFieldScene", "updateFieldMeta"]
      .map(scriptFunction)
      .join("\n"),
    ctx
  );
  const scene = ctx.buildFieldScene([
    { path: "a.jpg", cluster: 0, position: [0, 0, 0.1], density: 0.9, neighbors: [{ path: "b.jpg", score: 0.91, mutual: true }, { path: "c.jpg", score: 0.65, mutual: false }] },
    { path: "b.jpg", cluster: 0, position: [0.1, 0.1, 0.1], density: 0.88, neighbors: [{ path: "a.jpg", score: 0.91, mutual: true }] },
    { path: "c.jpg", cluster: 0, position: [0.6, -0.3, -0.1], density: 0.5, neighbors: [] },
  ]);
  assert.equal(scene.length, 3);
  assert.equal(scene[0].rep, true);
  assert.equal(ctx.field.ambientEdges.length, 1);
  ctx.field.scene = scene;
  ctx.updateFieldMeta(scene[0], [{ node: scene[1], score: 0.91, mutual: true }]);
  assert.match(ctx.fieldUI.metaText.textContent, /a\.jpg.*1 kin.*91%/);
  assert.equal(ctx.fieldUI.metaActions.hidden, false);
});

test("atlas halo mode assigns exploded wing slots around the central 3D galaxy", () => {
  const ctx = vm.createContext({
    state: { mode: "home", atlasMode: "halo" },
    field: { width: 1400, height: 900, haloCards: new Map(), haloKey: "", scene: [] },
    fieldUI: {},
  });
  vm.runInContext(
    ["aspectRatio", "fieldResultScore", "haloWingSlots", "createOrreryEl", "updateOrreryEl", "syncHaloCards"].map(scriptFunction).join("\n"),
    ctx
  );
  const hero = { index: 0, item: { path: "hero.jpg", width: 400, height: 300 }, screen: { x: 640, y: 420 } };
  const kin = [
    { node: { index: 1, item: { path: "k1.jpg", width: 300, height: 400 }, screen: { x: 610, y: 360 } }, score: 0.94, mutual: true },
    { node: { index: 2, item: { path: "k2.jpg", width: 400, height: 300 }, screen: { x: 770, y: 400 } }, score: 0.91, mutual: true },
    { node: { index: 3, item: { path: "k3.jpg", width: 400, height: 300 }, screen: { x: 790, y: 500 } }, score: 0.74, mutual: false },
  ];
  ctx.syncHaloCards(hero, kin, false);
  assert.equal(ctx.field.haloCards.size, 4);
  const heroCard = ctx.field.haloCards.get(0);
  const tightKin = ctx.field.haloCards.get(2);
  const bridgeKin = ctx.field.haloCards.get(3);
  assert.equal(heroCard.primary, true);
  assert.equal(heroCard.side, "L");
  assert.equal(tightKin.side, "R");
  // Similarity-driven scale: tighter mutual kin is larger than distant bridge kin.
  assert.ok(tightKin.th > bridgeKin.th);
  // All exploded cards stay clear of the central optical dial.
  const dialR = Math.min(1400 * 0.215, 900 * 0.295);
  for (const card of ctx.field.haloCards.values()) {
    const dist = Math.hypot(card.tx - 700, card.ty - 450);
    assert.ok(dist > dialR, `card ${card.node.index} overlapped dial (${dist} <= ${dialR})`);
  }
});

test("lightbox side rail supports atlas jump, info toggle, similar search, and two-step delete", async () => {
  assert.doesNotMatch(html, /id="lbZoomBtn"|id="lightboxSelect"/);
  assert.match(html, /class="lightbox-nav"[\s\S]*id="prevBtn"[\s\S]*id="lightboxCount"[\s\S]*id="nextBtn"/);
  assert.match(html, /\.lightbox-stage\{[^}]*grid-template-rows:minmax\(0,1fr\)/);
  assert.match(html, /\.lightbox-stage img,\.lightbox-stage video\{[^}]*max-height:calc\(100dvh - 144px\)/);

  const mk = () => ({
    hidden: false, disabled: false, textContent: "", dataset: {}, style: {}, attrs: {},
    classes: new Set(),
    setAttribute(k, v) { this.attrs[k] = v; },
    classList: {
      add(c) { this._s.add(c); }, remove(c) { this._s.delete(c); },
      toggle(c, on) { on ? this._s.add(c) : this._s.delete(c); },
    },
  });
  const wrap = () => { const n = mk(); n.classList._s = n.classes; return n; };
  const lbUI = {
    info: wrap(), dims: wrap(), caption: wrap(), similar: wrap(), atlas: wrap(),
    copyImg: wrap(), copyPath: wrap(), raw: wrap(), infoBtn: wrap(), del: wrap(), delTip: wrap(),
  };
  const el = {
    lightbox: Object.assign(wrap(), { showModal() {}, close() {} }),
    lightboxImg: wrap(), video: Object.assign(wrap(), { pause() {}, removeAttribute() {} }),
    count: wrap(), path: wrap(), score: wrap(), prev: wrap(), next: wrap(),
  };
  const searched = [];
  let atlasToggled = 0;
  let fieldDrawn = 0;
  let deletedReq = null;
  const field = {
    byPath: new Map([["/p/a.jpg", { index: 3, x: 0.2, y: -0.1, z: 0.4 }]]),
    pinned: -1, hover: -1,
  };
  const ctx = vm.createContext({
    state: {
      mode: "home", atlasActive: false, atlasMode: "halo",
      modelReady: true, loaded: 2, atlasToken: 0,
      items: [{ path: "/p/a.jpg" }, { path: "/p/b.jpg" }],
      homeItems: [{ path: "/p/a.jpg" }, { path: "/p/b.jpg" }],
      homeAtlasItems: [], atlasMap: new Map([["/p/a.jpg", {}]]),
      selected: new Set(), lightboxItems: [], lightboxIndex: 0,
    },
    el, lbUI, lbState: { info: false, deleteTimer: 0, copyTimer: 0, pathTimer: 0 }, field,
    document: { body: wrap(), documentElement: wrap() },
    setTimeout: () => 1, clearTimeout: () => {},
    toast() {}, configure() {}, renderInitial() {}, updateStatusUI() {},
    requestFieldDraw() { fieldDrawn++; },
    toggleAtlas: async () => { atlasToggled++; ctx.state.atlasActive = true; },
    requireModel: () => true,
    searchImage: opts => searched.push(opts),
    fetch: async (url, opts) => {
      deletedReq = { url, body: JSON.parse(opts.body) };
      return { ok: true, json: async () => ({ deleted: 1, failed: [] }) };
    },
  });
  vm.runInContext(
    [
      "basename", "source", "toggleLightboxInfo", "disarmLightboxDelete",
      "lightboxSimilar", "lightboxShowInAtlas", "lightboxDelete",
      "openLightbox", "closeLightbox", "updateLightbox",
    ].map(scriptFunction).join("\n"),
    ctx
  );

  ctx.openLightbox(0, [
    { path: "/p/a.jpg", width: 1200, height: 800, score: 0.91 },
    { path: "/p/b.jpg", width: 800, height: 600 },
  ]);
  assert.equal(lbUI.dims.textContent, "1200 × 800");
  assert.match(lbUI.caption.textContent, /a\.jpg.*1200 × 800.*91%/);

  ctx.toggleLightboxInfo();
  assert.equal(lbUI.info.hidden, false);
  assert.equal(lbUI.infoBtn.attrs["aria-pressed"], "true");

  await ctx.lightboxShowInAtlas();
  assert.equal(atlasToggled, 1);
  assert.equal(field.pinned, 3);
  assert.equal(fieldDrawn, 1);

  ctx.openLightbox(0, [{ path: "/p/a.jpg" }, { path: "/p/b.jpg" }]);
  ctx.lightboxSimilar();
  assert.equal(searched.length, 1);
  assert.equal(searched[0].path, "/p/a.jpg");

  // Reopen and verify two-step delete arming before disk removal.
  ctx.openLightbox(0, [{ path: "/p/a.jpg" }, { path: "/p/b.jpg" }]);
  await ctx.lightboxDelete();
  assert.equal(deletedReq, null);
  assert.equal(lbUI.del.dataset.armed, "true");
  await ctx.lightboxDelete();
  assert.deepEqual(deletedReq, { url: "/delete", body: { paths: ["/p/a.jpg"] } });
  assert.equal(ctx.state.lightboxItems.length, 1);
  assert.equal(ctx.state.lightboxItems[0].path, "/p/b.jpg");
});
