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
