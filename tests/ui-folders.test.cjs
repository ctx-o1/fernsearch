const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const html = fs.readFileSync(path.join(__dirname, "../src/fern/templates/index.html"), "utf8");
function functions(context, ...names) {
  const lines = html.split(/\r?\n/);
  for (const name of names) {
    const source = lines.find(line => new RegExp(`^\\s*(async )?function ${name}\\(`).test(line));
    assert.ok(source, `Missing ${name}`);
    vm.runInContext(source, context);
  }
}

function node() {
  const classes = new Set();
  return {
    children: [], dataset: {}, attributes: {}, textContent: "", disabled: false,
    classList: { add(value) { classes.add(value); }, remove(value) { classes.delete(value); }, toggle(value, enabled) { enabled ? classes.add(value) : classes.delete(value); } },
    append(...items) { this.children.push(...items); },
    replaceChildren(...items) { this.children = items; },
    addEventListener(name, handler) { (this.events ||= {})[name] = handler; },
    get options() { return this.children; },
    setAttribute(key, value) { this.attributes[key] = value; },
    get innerHTML() { throw new Error("Folder paths must be rendered as text"); },
    set innerHTML(value) { throw new Error("Folder paths must be rendered as text"); },
  };
}

function harness() {
  const messages = [];
  const state = {
    rootId: "photos", directory: "/photos/trips", folders: [{ id: "photos", path: "/photos" }],
    atlasMap: new Map(), atlasToken: 0, token: 0, loaded: 2, items: [], mode: "home",
    homeTemplate: 0, trail: [], modelReady: true, indexing: false, folderRequestPending: false,
    folderRuns: new Map(), fieldViews: { home: { yaw: 0.3, pitch: 0.2, zoom: 1.75 } },
  };
  const folderUI = { notice: node(), list: node(), root: node(), directory: node(), directoryWrap: node(), all: node(), label: node(), searchLabel: node(), loadStatus: node(), retry: node() };
  const context = vm.createContext({
    state, folderUI, URLSearchParams, AbortController, URL, setTimeout, clearTimeout,
    el: { input: { value: "", blur() {}, setAttribute() {} }, loadingText: node(), index: node(), folder: { value: "/new" } },
    field: { inertia: { x: 0, y: 0 }, frame: 0 }, homeTemplates: [[]],
    document: { createElement: node },
    cancel() {}, resetSelection() {}, renderTrail() {}, configure() {}, renderInitial() {}, resetFieldView() {},
    setMode(mode) { state.mode = mode; }, showEmpty(title, detail) { assert.fail(`${title}: ${detail}`); },
    requireModel() { return true; }, closeDrawer() {}, updateStatusUI() {}, updateFolderControls() {},
    loadFolders: async () => [], getStatus: async () => {},
    scopeName: () => "photos", toast(message, kind) { messages.push({ message, kind }); },
  });
  context.messages = messages;
  return context;
}

test("a slow folder request does not block status and gallery recovery", { timeout: 1000 }, async () => {
  const ctx = harness();
  ctx.state.loaded = 0;
  ctx.state.mode = "empty";
  ctx.fetch = async () => ({ ok: true, json: async () => ({ model_ready: true, loaded: 22396 }) });
  ctx.loadFolders = () => new Promise(() => {});
  let galleryLoaded = false;
  ctx.loadHome = () => { galleryLoaded = true; };
  functions(ctx, "getStatus");

  await ctx.getStatus();

  assert.equal(ctx.state.modelReady, true);
  assert.equal(ctx.state.loaded, 22396);
  assert.equal(ctx.state.statusUnavailable, false);
  assert.equal(galleryLoaded, true);
});

test("folder switches preserve the camera and request the selected subset", async () => {
  const ctx = harness();
  ctx.state.atlasActive = true;
  const position = [0.3, 0.4, -0.2];
  const existing = { position: [-0.5, 0.2, 0.3], cluster: 0 };
  ctx.state.atlasMap.set("/other/image.jpg", existing);
  ctx.resetFieldView = () => assert.fail("Scope switches must preserve orientation");
  ctx.fetch = async input => {
    const url = new URL(input, "http://localhost");
    assert.equal(url.pathname, "/api/atlas");
    assert.equal(url.searchParams.get("root_id"), "photos");
    assert.equal(url.searchParams.get("directory"), "/photos/trips");
    return { ok: true, json: async () => ({ points: [{ path: "/photos/trips/one.jpg", position, cluster: 1 }], next_offset: null }) };
  };
  functions(ctx, "scopeQuery", "frameFolderView", "fetchAtlasPoints", "loadHome");

  await ctx.loadHome({ preserveView: true });

  assert.equal(ctx.state.fieldViews.home.yaw, 0.3);
  assert.equal(ctx.state.fieldViews.home.pitch, 0.2);
  assert.deepEqual(Array.from(ctx.state.fieldViews.home.center), position);
  assert.equal(ctx.state.items[0].position, position);
  assert.equal(ctx.state.atlasMap.get("/other/image.jpg"), existing);
});

test("All library removes both folder filters and scope selection preserves view", () => {
  const ctx = harness();
  let requested;
  ctx.loadHome = options => { requested = options; };
  ctx.renderFolderScopes = () => {};
  functions(ctx, "selectScope", "scopeQuery");

  ctx.selectScope("", "");

  assert.equal(ctx.state.rootId, "");
  assert.equal(ctx.state.directory, "");
  assert.equal(ctx.scopeQuery(true).toString(), "");
  assert.equal(requested.preserveView, true);
});

test("a freshly listed folder can be browsed before an older zero count refreshes", async () => {
  const ctx = harness();
  ctx.state.atlasActive = true;
  ctx.state.loaded = 0;
  ctx.state.folders[0].count = 1;
  ctx.fetch = async () => ({ ok: true, json: async () => ({ points: [{ path: "/photos/trips/new.jpg", position: [0, 0, 0] }], next_offset: null }) });
  functions(ctx, "scopeQuery", "frameFolderView", "fetchAtlasPoints", "loadHome");

  await ctx.loadHome({ preserveView: true });

  assert.equal(ctx.state.mode, "home");
  assert.equal(ctx.state.items[0].path, "/photos/trips/new.jpg");
});

test("opening the library refreshes status before loading folders added by the CLI", async () => {
  const ctx = harness();
  ctx.state.loaded = 0;
  ctx.state.mode = "empty";
  ctx.el.drawer = node();
  ctx.el.scrim = node();
  let loadedAtBrowse, loadedAtFolderRefresh;
  ctx.loadHome = () => { loadedAtBrowse = ctx.state.loaded; };
  ctx.loadFolders = async () => { loadedAtFolderRefresh = ctx.state.loaded; };
  ctx.fetch = async () => ({ ok: true, json: async () => ({ model_ready: true, loaded: 2 }) });
  functions(ctx, "getStatus", "openDrawer");
  const refresh = ctx.getStatus;
  let pending;
  ctx.getStatus = () => { pending = refresh(); return pending; };

  ctx.openDrawer();
  await pending;

  assert.equal(loadedAtFolderRefresh, 2);
  assert.equal(loadedAtBrowse, 2);
  assert.equal(ctx.el.drawer.ariaHidden, "false");
});

test("returning to the browser refreshes externally changed library state without idle polling", () => {
  const ctx = harness();
  const windowEvents = {}, documentEvents = {};
  let refreshes = 0;
  ctx.addEventListener = (name, handler) => { windowEvents[name] = handler; };
  ctx.document.addEventListener = (name, handler) => { documentEvents[name] = handler; };
  ctx.getStatus = () => { refreshes++; };
  functions(ctx, "bindLibraryRefresh");

  ctx.bindLibraryRefresh();
  windowEvents.focus();
  ctx.document.visibilityState = "hidden";
  documentEvents.visibilitychange();
  ctx.document.visibilityState = "visible";
  documentEvents.visibilitychange();

  assert.equal(refreshes, 2);
});

test("text search scopes to the root while the subfolder stays a browsing filter", async () => {
  const ctx = harness();
  let body;
  ctx.fetch = async (_, options) => {
    body = JSON.parse(options.body);
    return { ok: true, json: async () => ({ results: [] }) };
  };
  ctx.showTextResults = () => {};
  functions(ctx, "searchText", "addAtlasPosition");

  await ctx.searchText("trees");

  assert.equal(body.root_id, "photos");
  assert.equal(body.query, "trees");
  assert.equal(Object.hasOwn(body, "directory"), false);
  assert.match(ctx.el.loadingText.textContent, /Search in photos/);
});

test("image search sends the selected root without narrowing to a subfolder", async () => {
  const ctx = harness();
  class Form {
    constructor() { this.values = new Map(); }
    append(key, value) { this.values.set(key, value); }
  }
  ctx.FormData = Form;
  let form;
  ctx.fetch = async (_, options) => {
    form = options.body;
    return { ok: true, json: async () => ({ results: [{ path: "/photos/another.jpg", position: [0, 1, 0] }] }) };
  };
  functions(ctx, "searchImage", "addAtlasPosition", "basename");

  await ctx.searchImage({ path: "/photos/trips/one.jpg" });

  assert.equal(form.values.get("root_id"), "photos");
  assert.equal(form.values.has("directory"), false);
  assert.equal(ctx.state.mode, "image");
});

test("scope label explains whole-root search when a subfolder is selected", () => {
  const ctx = harness();
  functions(ctx, "selectedFolder", "basename", "directoryName", "updateScopeUI");

  ctx.updateScopeUI();

  assert.equal(ctx.folderUI.label.textContent, "Browsing: trips");
  assert.match(ctx.folderUI.searchLabel.textContent, /Search in photos.*whole folder/);
});

test("new folders register through the folder API with still-image indexing", async () => {
  const ctx = harness();
  let request;
  ctx.fetch = async (url, options) => {
    request = { url, body: JSON.parse(options.body) };
    return { ok: true, json: async () => ({ success: true, folder: { id: "new", path: "/new" } }) };
  };
  functions(ctx, "startIndex");

  await ctx.startIndex(false);

  assert.equal(request.url, "/folders");
  assert.deepEqual(request.body, { path: "/new", include_media: false });
  assert.equal(ctx.state.indexing, true);
  assert.equal(ctx.state.activeFolderJob.id, "new");
});

test("removing a folder confirms source preservation and only deletes its index", async () => {
  const ctx = harness();
  ctx.state.modelReady = false;
  ctx.requireModel = () => assert.fail("Index removal must work before model readiness");
  let confirmation, request;
  ctx.confirm = message => { confirmation = message; return true; };
  ctx.fetch = async (url, options) => {
    request = { url, method: options.method };
    return { ok: true, json: async () => ({ success: true }) };
  };
  ctx.loadHome = () => {};
  functions(ctx, "folderAction");

  await ctx.folderAction({ id: "photos", path: "/photos" }, "remove");

  assert.match(confirmation, /Source files are kept/);
  assert.deepEqual(request, { url: "/folders/photos", method: "DELETE" });
  assert.match(ctx.folderUI.notice.textContent, /Source files were kept/);
});

test("busy responses retain the folder error instead of claiming work started", async () => {
  const ctx = harness();
  ctx.fetch = async () => ({ ok: false, status: 409, json: async () => ({ detail: "A folder job is already running" }) });
  functions(ctx, "folderAction");

  await ctx.folderAction({ id: "photos", path: "/photos" }, "refresh");

  assert.equal(ctx.state.indexing, false);
  assert.match(ctx.folderUI.notice.textContent, /already running/);
  assert.equal(ctx.messages.at(-1).kind, "error");
});

test("persisted partial failures produce one accurate notification", () => {
  const ctx = harness();
  functions(ctx, "reportFolderRuns", "folderRunText", "basename");
  const folder = { id: "photos", path: "/photos", last_run: { status: "running", started_at: "one" } };
  ctx.reportFolderRuns([folder], false);
  assert.equal(ctx.messages.length, 0);
  folder.last_run = { status: "completed_with_errors", started_at: "one", finished_at: "two", processed: 4, skipped: 2, failed: 1, error: "one image could not be decoded" };
  ctx.reportFolderRuns([folder], true);
  ctx.reportFolderRuns([folder], true);

  assert.equal(ctx.messages.length, 1);
  assert.equal(ctx.messages[0].kind, "error");
  assert.match(ctx.folderUI.notice.textContent, /Finished with errors.*1 failed.*could not be decoded/);
});

test("folder controls allow index removal while the model loads and block mutations when busy", () => {
  const ctx = harness();
  const buttons = ["browse", "refresh", "reindex", "remove"].map(action => ({ dataset: { folderAction: action } }));
  ctx.folderUI.list.querySelectorAll = () => buttons;
  ctx.state.modelReady = false;
  functions(ctx, "updateFolderControls");

  ctx.updateFolderControls();

  assert.deepEqual(buttons.map(button => button.disabled), [false, true, true, false]);
  ctx.state.indexing = true;
  ctx.updateFolderControls();
  assert.deepEqual(buttons.map(button => button.disabled), [false, true, true, true]);
});

test("saved paths and failure messages are rendered as text", () => {
  const ctx = harness();
  const unsafePath = '/photos/<img src=x onerror="bad()">';
  ctx.state.folders = [{ id: "photos", path: unsafePath, count: 3, last_run: { status: "failed", error: "<script>bad()</script>" } }];
  functions(ctx, "renderFolders", "folderRunText");

  ctx.renderFolders();

  const row = ctx.folderUI.list.children[0];
  assert.equal(row.children[0].textContent, unsafePath);
  assert.equal(row.children[3].textContent, "<script>bad()</script>");
  assert.deepEqual(row.children[4].children.map(button => button.textContent), ["Browse", "Refresh", "Rebuild", "Remove index"]);
});

function folderLoader(cached = false) {
  const ctx = harness();
  Object.assign(ctx.state, {
    foldersLoaded: cached, foldersLoading: false, foldersError: "", foldersPromise: null,
    folders: cached ? [{ id: "photos", path: "/photos", count: 2, directories: [{ path: "/photos/trips", count: 1 }] }] : [],
    rootId: cached ? "photos" : "", directory: cached ? "/photos/trips" : "",
  });
  ctx.el.drawer = node();
  ctx.el.drawer.ariaHidden = "true";
  ctx.loadHome = () => assert.fail("Folder loading must preserve the current view");
  functions(ctx, "selectedFolder", "basename", "directoryName", "updateScopeUI", "renderFolderScopes", "folderRunText", "renderFolders", "reportFolderRuns", "updateFolderLoadUI", "loadFolders");
  if (cached) ctx.renderFolderScopes();
  const timers = new Map(), cleared = [];
  let timerId = 0;
  ctx.setTimeout = (callback, delay) => {
    const id = ++timerId;
    timers.set(id, { callback, delay });
    return id;
  };
  ctx.clearTimeout = id => { cleared.push(id); timers.delete(id); };
  return { ctx, timers, cleared };
}

test("first folder request visibly loads before model readiness can enable the selector", async () => {
  const { ctx, timers, cleared } = folderLoader();
  let finish, requests = 0;
  ctx.fetch = () => { requests++; return new Promise(resolve => { finish = resolve; }); };
  const loading = ctx.loadFolders();
  const duplicate = ctx.loadFolders();

  assert.equal(ctx.state.modelReady, true);
  assert.equal(ctx.folderUI.root.disabled, true);
  assert.equal(ctx.folderUI.root.attributes["aria-busy"], "true");
  assert.equal(ctx.folderUI.root.children[0].textContent, "Loading folders…");
  assert.equal(ctx.folderUI.loadStatus.textContent, "Loading folders…");
  assert.equal(ctx.folderUI.loadStatus.hidden, false);
  assert.equal(ctx.folderUI.retry.hidden, true);
  assert.match(html, /<select id="rootScope" disabled[^>]*><option value="">Loading folders…<\/option>/);
  await Promise.resolve();
  assert.equal(requests, 1);
  assert.equal([...timers.values()][0].delay, 10000);
  finish({ ok: true, json: async () => ({ folders: [{ id: "photos", path: "/photos", count: 2 }] }) });
  await Promise.all([loading, duplicate]);

  assert.equal(ctx.folderUI.root.disabled, false);
  assert.equal(ctx.folderUI.root.attributes["aria-busy"], "false");
  assert.equal(ctx.folderUI.root.children[0].textContent, "All library");
  assert.equal(ctx.folderUI.root.children[1].value, "photos");
  assert.equal(ctx.folderUI.loadStatus.hidden, true);
  assert.equal(ctx.state.foldersPromise, null);
  assert.equal(ctx.state.foldersLoading, false);
  assert.equal(timers.size, 0);
  assert.equal(cleared.length, 1);
});

test("folder timeout aborts a hanging request, exposes retry in Library and releases deduplication", async () => {
  const { ctx, timers, cleared } = folderLoader();
  let signal, requests = 0;
  ctx.fetch = (_, options) => {
    requests++;
    signal = options.signal;
    // Even a transport which never rejects on abort must release the pending request.
    return new Promise(() => {});
  };
  const loading = ctx.loadFolders();
  await Promise.resolve();
  const [id, timer] = [...timers][0];
  timer.callback();
  assert.equal(await loading, null);

  assert.equal(signal.aborted, true);
  assert.equal(ctx.state.foldersPromise, null);
  assert.equal(ctx.state.foldersLoading, false);
  assert.equal(ctx.folderUI.root.disabled, true);
  assert.equal(ctx.folderUI.root.children[0].textContent, "Folders unavailable");
  assert.match(ctx.folderUI.loadStatus.textContent, /timed out.*Try again/);
  assert.equal(ctx.folderUI.loadStatus.hidden, false);
  assert.equal(ctx.folderUI.retry.hidden, false);
  assert.equal(ctx.folderUI.retry.disabled, false);
  assert.equal(ctx.el.drawer.ariaHidden, "true");
  const scopeBar = html.match(/<nav class="scope-bar"[\s\S]*?<\/nav>/)[0];
  assert.match(scopeBar, /id="folderLoadStatus"/);
  assert.match(scopeBar, /id="retryFoldersBtn"/);
  const library = html.match(/<aside class="drawer"[\s\S]*?<\/aside>/)[0];
  assert.ok(library.includes(scopeBar), "Folder selection and retry belong inside Library");
  assert.ok(cleared.includes(id));

  ctx.fetch = async () => {
    requests++;
    return { ok: true, json: async () => ({ folders: [{ id: "photos", path: "/photos" }] }) };
  };
  await ctx.loadFolders();

  assert.equal(requests, 2);
  assert.equal(ctx.state.foldersLoaded, true);
  assert.equal(ctx.folderUI.root.disabled, false);
  assert.equal(ctx.folderUI.retry.hidden, true);
  assert.equal(ctx.folderUI.loadStatus.hidden, true);
  assert.equal(timers.size, 0);
});

test("background folder failure keeps cached choices, scope, camera and durable notices usable", async () => {
  const { ctx, timers } = folderLoader(true);
  const cached = ctx.state.folders;
  const options = [...ctx.folderUI.root.children];
  const camera = ctx.state.fieldViews.home;
  ctx.folderUI.notice.textContent = "Photos: Finished with errors · 1 failed";
  const message = '<img src=x onerror="bad()">';
  ctx.fetch = async () => { throw new Error(message); };

  const loading = ctx.loadFolders();
  assert.equal(ctx.folderUI.root.disabled, false);
  assert.equal(ctx.folderUI.loadStatus.textContent, "Refreshing folders…");
  assert.equal(await loading, null);

  assert.equal(ctx.state.folders, cached);
  assert.deepEqual(ctx.folderUI.root.children, options);
  assert.equal(ctx.folderUI.root.disabled, false);
  assert.equal(ctx.state.rootId, "photos");
  assert.equal(ctx.state.directory, "/photos/trips");
  assert.equal(ctx.state.fieldViews.home, camera);
  assert.equal(ctx.folderUI.loadStatus.textContent, "Could not load folders. " + message + " Showing saved folders.");
  assert.equal(ctx.folderUI.loadStatus.hidden, false);
  assert.equal(ctx.folderUI.retry.hidden, false);
  assert.equal(ctx.folderUI.notice.textContent, "Photos: Finished with errors · 1 failed");
  assert.equal(ctx.state.foldersPromise, null);
  assert.equal(timers.size, 0);
});

test("a synchronous folder fetch failure also clears its timer and can retry", async () => {
  const { ctx, timers } = folderLoader();
  ctx.fetch = () => { throw new Error("Connection lost"); };
  assert.equal(await ctx.loadFolders(), null);
  assert.equal(ctx.state.foldersPromise, null);
  assert.equal(timers.size, 0);
  assert.match(ctx.folderUI.loadStatus.textContent, /Connection lost/);
  ctx.fetch = async () => ({ ok: true, json: async () => ({ folders: [] }) });
  await ctx.loadFolders();
  assert.equal(ctx.state.foldersLoaded, true);
  assert.equal(ctx.folderUI.root.disabled, false);
  assert.equal(ctx.folderUI.root.children[0].textContent, "All library");
});

test("locked folder mode disables root switching, hides Add folder and Remove index, and prevents escaping scope", async () => {
  const ctx = harness();
  ctx.folderUI.addSection = node();
  ctx.state.lockedScope = {
    root_id: "photos",
    directory: "/photos/trips",
    root_path: "/photos",
    path: "/photos/trips",
    name: "trips",
  };
  ctx.state.rootId = "photos";
  ctx.state.directory = "/photos/trips";
  ctx.state.folders = [
    {
      id: "photos",
      path: "/photos",
      count: 4,
      directories: [
        { path: "/photos/trips", count: 4 },
        { path: "/photos/trips/beach", count: 2 },
      ],
    },
  ];
  ctx.state.foldersLoaded = true;
  let loadHomeCalled = 0;
  ctx.loadHome = () => { loadHomeCalled++; };
  functions(
    ctx,
    "selectedFolder",
    "basename",
    "directoryName",
    "scopeName",
    "updateScopeUI",
    "renderFolderScopes",
    "folderRunText",
    "renderFolders",
    "updateFolderLoadUI",
    "selectScope"
  );

  ctx.renderFolderScopes();
  ctx.renderFolders();
  ctx.updateFolderLoadUI();

  assert.equal(ctx.folderUI.root.disabled, true);
  assert.equal(ctx.folderUI.all.hidden, true);
  assert.equal(ctx.folderUI.addSection.hidden, true);
  assert.equal(ctx.folderUI.root.children.length, 1);
  assert.equal(ctx.folderUI.root.children[0].value, "photos");
  assert.equal(ctx.folderUI.directory.children[0].value, "/photos/trips");
  assert.equal(ctx.folderUI.directory.children[1].value, "/photos/trips/beach");
  assert.equal(ctx.folderUI.label.textContent, "Browsing: trips");

  // Rendered saved folder actions omit "remove"
  const actionsWrap = ctx.folderUI.list.children[0].children.at(-1);
  const actionIds = actionsWrap.children.map(btn => btn.dataset.folderAction);
  assert.deepEqual(actionIds, ["browse", "refresh", "reindex"]);

  // Attempting to clear scope cannot escape the locked folder/subfolder
  ctx.selectScope("", "");
  assert.equal(ctx.state.rootId, "photos");
  assert.equal(ctx.state.directory, "/photos/trips");
  assert.equal(loadHomeCalled, 1);

  // Navigating into a nested subfolder stays allowed
  ctx.selectScope("photos", "/photos/trips/beach");
  assert.equal(ctx.state.rootId, "photos");
  assert.equal(ctx.state.directory, "/photos/trips/beach");
  assert.equal(ctx.folderUI.label.textContent, "Browsing: beach");
});
