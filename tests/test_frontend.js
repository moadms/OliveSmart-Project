const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');

const html = fs.readFileSync(path.join('frontend-react', 'index.html'), 'utf8');
const functions = [...html.matchAll(/^        (?:async )?function (\w+)\(/gm)];
function source(name) {
    const index = functions.findIndex(match => match[1] === name);
    assert.notEqual(index, -1, `Missing function ${name}`);
    const end = functions[index + 1]
        ? functions[index + 1].index
        : html.indexOf('// Exposer les variables clés', functions[index].index);
    return html.slice(functions[index].index, end);
}

function app(fetch) {
    const elements = new Map();
    const getElementById = id => {
        if (!elements.has(id)) {
            const classes = new Set();
            elements.set(id, {
                textContent: '', innerHTML: '', disabled: false,
                get innerText() { return this.textContent; },
                set innerText(value) { this.textContent = value; },
                classList: {
                    toggle(name, force) { force ? classes.add(name) : classes.delete(name); },
                    contains(name) { return classes.has(name); },
                    add(name) { classes.add(name); },
                    remove(name) { classes.delete(name); }
                }
            });
        }
        return elements.get(id);
    };
    const context = vm.createContext({
        fetch, AbortController, AbortSignal, setTimeout, clearTimeout, performance,
        console: { error() {}, warn() {} }, document: { getElementById },
        currentActiveTab: 'MAP_SAT', modelAvailability: { drone: null, satellite: null },
        analysisInProgress: false, currentVertices: [{}, {}, {}], map: null,
        isAnalysisCompleted: false, ALL_TREES_DATABASE: [], activeTreesList: [],
        imageRoiPoints: [], imageDetectedTrees: [], selectedMediaTreeId: null,
        isImageAnalyzed: false, imageDetectionDisplayMode: 'olive', experimentalTreeDetections: [],
        experimentalLane: 'tree', loadedMeknesSample: null,
        renderLeafletBoxes() {}, renderSvgBoxes() {}, redrawImageCanvas() {},
        captureMediaToBase64() { return 'data:image/jpeg;base64,fixture'; },
        updateStatisticsDisplay() {}, showTreeDetails() {}, showToastNotification() {}
    });
    for (const name of ['requestAI', 'updateAnalysisAvailability', 'showAnalysisFailure',
        'loadVerifiedModelMetrics', 'runYoloAnalysis', 'runImageAnalysis', 'clearExperimentalTreeResult',
        'enterPlatformAfterIntro', 'replayPlatformIntro', 'initPromoLanding']) {
        vm.runInContext(source(name), context);
    }
    return { context, element: getElementById };
}

function response(status, body) {
    return { ok: status < 400, status, text: async () => JSON.stringify(body), json: async () => body };
}

test('video overlay draws detections over the captured frame, not the advancing video', () => {
    const calls = [];
    const ctx = {
        clearRect() {}, drawImage(...args) { calls.push(args); },
    };
    const frame = { name: 'analysed frame' };
    const canvas = { clientWidth: 500, clientHeight: 400, getContext: () => ctx };
    const context = vm.createContext({
        document: { getElementById: id => id === 'videoRoiCanvas' ? canvas : {} },
        getRenderedMediaRect: () => ({ rx: 10, ry: 20, rw: 480, rh: 360 }),
        videoRoiPoints: [], lastTrackedFrame: frame, lastTrackRes: null,
    });
    vm.runInContext(source('redrawVideoCanvas'), context);
    context.redrawVideoCanvas([]);
    assert.deepEqual(calls, [[frame, 10, 20, 480, 360]]);
    context.lastTrackedFrame = null;
    context.redrawVideoCanvas([]);
    assert.equal(calls.length, 1);
});

test('drone-only deployment blocks satellite and exposes the usable image mode', async () => {
    const { context, element } = app(async () => response(200, {
        drone: { version: 'fixture' }, satellite: { status: 'MODEL_UNAVAILABLE' }
    }));
    await context.loadVerifiedModelMetrics();
    assert.equal(element('btnAnalyzeYolo').disabled, true);
    assert.match(element('modelAvailabilityMessage').textContent, /satellite absent/);
    assert.equal(element('btnUseDrone').classList.contains('hidden'), false);
    context.currentActiveTab = 'UPLOAD_IMAGE';
    context.updateAnalysisAvailability();
    assert.equal(element('btnAnalyzeYolo').disabled, false);
});

test('known model failure is actionable, not retried against Python or shown as zero trees', async () => {
    let calls = 0;
    const { context, element } = app(async () => {
        calls++;
        return response(503, {
            detail: 'Satellite checkpoint missing', code: 'MODEL_UNAVAILABLE', domain: 'satellite'
        });
    });
    await context.runYoloAnalysis();
    assert.equal(calls, 1);
    assert.equal(element('resTotalTrees').textContent, 'Non analysé');
    assert.match(element('resSubtitle').textContent, /Satellite checkpoint missing/);
    assert.equal(element('btnAnalyzeYolo').disabled, true);
    assert.equal(context.analysisInProgress, false);
});

test('image failure clears stale detections and displays the server cause', async () => {
    const { context, element } = app(async () => response(503, {
        error: 'Drone checkpoint missing', code: 'MODEL_UNAVAILABLE', domain: 'drone'
    }));
    context.currentActiveTab = 'UPLOAD_IMAGE';
    context.activeTreesList = [{ id: 1 }];
    context.imageDetectedTrees = [{ id: 1 }];
    context.selectedMediaTreeId = 1;
    element('resTotalTrees').textContent = '42 oliviers';
    await context.runImageAnalysis();
    assert.equal(context.activeTreesList.length, 0);
    assert.equal(context.imageDetectedTrees.length, 0);
    assert.equal(context.selectedMediaTreeId, null);
    assert.equal(element('resTotalTrees').textContent, 'Non analysé');
    assert.match(element('resSubtitle').textContent, /Drone checkpoint missing/);
    assert.equal(element('btnAnalyzeYolo').disabled, true);
});

test('completed zero detections are not described as proof of bare ground', async () => {
    const { context, element } = app(async () => response(200, {
        analysisStatus: 'COMPLETE', trees: [], totalTrees: 0,
        model: { version: 'fixture' }, inferenceTimeMs: 1
    }));
    context.currentActiveTab = 'UPLOAD_IMAGE';
    await context.runImageAnalysis();
    assert.equal(context.isImageAnalyzed, true);
    assert.match(element('treeDetailContainer').innerHTML, /ne prouve pas/);
});

test('bounded request aborts and does not classify a timeout as a missing model', async () => {
    const { context } = app((_url, options) => new Promise((_resolve, reject) => {
        options.signal.addEventListener('abort', () => {
            const error = new Error('aborted');
            error.name = 'AbortError';
            reject(error);
        });
    }));
    await assert.rejects(context.requestAI('http://localhost:8000/test', {}, 1),
        error => error.status === 408 && error.code === undefined);
});

test('promotional landing page autoplays intro video with audio fallback and opens full platform on completion or skip', () => {
    assert.ok(html.includes('id="landingSplashPage"'));
    assert.ok(html.includes('id="promoIntroVideo" src="olivesmart_promo_intro.mp4"'));
    assert.ok(html.includes('autoplay playsinline'));
    assert.ok(html.includes('id="btnToggleIntroAudio"'));
    assert.ok(html.includes('id="promoUnmuteBanner"'));
    assert.ok(html.includes('id="btnSkipIntro"'));
    assert.ok(html.includes('id="btnReplayIntro"'));

    const listeners = {};
    let invalidated = 0;
    let paused = false;
    let played = 0;
    const elements = new Map();
    const mkEl = id => {
        if (!elements.has(id)) {
            const cls = new Set();
            elements.set(id, {
                textContent: '', currentTime: 5, duration: 49, muted: false, volume: 1.0, paused: false,
                addEventListener(ev, fn) { (listeners[ev] ||= []).push(fn); },
                pause() { paused = true; },
                play() { played++; return Promise.resolve(); },
                classList: {
                    add(c) { cls.add(c); },
                    remove(c) { cls.delete(c); },
                    contains(c) { return cls.has(c); }
                }
            });
        }
        return elements.get(id);
    };
    const ctx = vm.createContext({
        document: { getElementById: mkEl },
        map: { invalidateSize() { invalidated++; } },
        setTimeout: fn => fn(),
        Promise,
    });
    for (const name of ['syncIntroAudioUi', 'toggleIntroAudio', 'enterPlatformAfterIntro', 'replayPlatformIntro', 'initPromoLanding']) {
        vm.runInContext(source(name), ctx);
    }
    ctx.initPromoLanding();
    assert.ok(listeners.ended && listeners.ended.length === 1);
    assert.equal(mkEl('promoIntroVideo').muted, false);
    assert.equal(played, 1);

    ctx.toggleIntroAudio(false);
    assert.equal(mkEl('promoIntroVideo').muted, true);
    assert.equal(mkEl('promoUnmuteBanner').classList.contains('hidden'), false);
    ctx.toggleIntroAudio(true);
    assert.equal(mkEl('promoIntroVideo').muted, false);
    assert.equal(mkEl('promoUnmuteBanner').classList.contains('hidden'), true);

    listeners.ended[0]();
    assert.equal(mkEl('landingSplashPage').classList.contains('hidden'), true);
    assert.equal(paused, true);
    assert.equal(invalidated, 1);

    ctx.replayPlatformIntro();
    assert.equal(mkEl('landingSplashPage').classList.contains('hidden'), false);
    assert.equal(mkEl('promoIntroVideo').currentTime, 0);
    assert.equal(mkEl('promoIntroVideo').muted, false);
    assert.equal(played, 2);
});

test('dashboard layout separates clean sidebar navigation from unobstructed workspace panels and full-page sections, keeping latest Kaggle models only', () => {
    const sidebarStart = html.indexOf('id="dashboardSidebar"');
    const sidebarEnd = html.indexOf('</nav>', sidebarStart);
    const shellStart = html.indexOf('id="mainWorkspaceShell"');
    const mapStart = html.indexOf('id="mapRightWorkspace"');
    const rightPanelsStart = html.indexOf('id="rightDashboardPanels"');
    const fullPagesStart = html.indexOf('id="workspaceFullPages"');
    const imgStart = html.indexOf('id="imageUploadContainer"');
    const imgEnd = html.indexOf('id="videoUploadContainer"', imgStart);
    assert.ok(sidebarStart > 0 && sidebarEnd > sidebarStart);
    assert.ok(shellStart > sidebarEnd && mapStart > shellStart);
    assert.ok(rightPanelsStart > mapStart && fullPagesStart > rightPanelsStart);
    assert.ok(html.includes('<aside') === false, 'No legacy aside element');
    const scriptStart = html.indexOf('<script>', shellStart);
    const sidebarMarkup = html.slice(sidebarStart, sidebarEnd);
    const workspaceMarkup = html.slice(shellStart, scriptStart);
    const imageViewerMarkup = html.slice(imgStart, imgEnd);

    for (const navId of ['navBtnDashboard', 'navBtnParcelles',
        'navBtnDrone', 'navBtnVideo', 'navBtnAnalyse', 'navBtnRapports', 'navBtnParametres', 'navBtnAide']) {
        assert.ok(sidebarMarkup.includes(`id="${navId}"`), `Missing ${navId} in dashboardSidebar`);
    }
    assert.equal(sidebarMarkup.includes('navBtnOsm'), false, 'Plans OSM button should be removed from sidebar');
    assert.equal(sidebarMarkup.includes('navBtnGoogleSat'), false, 'Duplicate Google Satellite button removed from sidebar');
    for (const id of ['btnAnalyzeYolo', 'dockedPanelAnalyse', 'dockedPanelParcelles', 'dockedPanelDrone',
        'mapParcelQuickTools', 'btnMapQuickTrace', 'btnMapQuickClear', 'btnFullscreenAnalyze',
        'tabMapSat', 'tabUploadImage', 'tabUploadVideo', 'imageExperimentalPanel',
        'imageDetectorControls', 'imageDetector', 'videoDetector',
        'meknesSampleSelect', 'otdSampleSelect', 'btnLoadOtdSample',
        'leafletMap', 'imageUploadContainer', 'videoUploadContainer', 'yoloHdContainer',
        'resultsCard', 'treeDetailContainer', 'alertsNotificationsCard',
        'fullPageRapports', 'fullPageParametres', 'fullPageAide',
        'aideModelMetricsSection', 'aideModelMetricsGrid', 'aideModelsStatusBadge']) {
        assert.ok(workspaceMarkup.includes(`id="${id}"`), `Missing ${id} in mainWorkspaceShell`);
    }

    // Only latest Kaggle Drone V3 model selectable; legacy model versions removed from UI
    const imgSelMarkup = workspaceMarkup.slice(workspaceMarkup.indexOf('id="imageDetector"'), workspaceMarkup.indexOf('</select>', workspaceMarkup.indexOf('id="imageDetector"')));
    const vidSelMarkup = workspaceMarkup.slice(workspaceMarkup.indexOf('id="videoDetector"'), workspaceMarkup.indexOf('</select>', workspaceMarkup.indexOf('id="videoDetector"')));
    assert.ok(imgSelMarkup.includes('<option value="standard" selected>'));
    assert.ok(vidSelMarkup.includes('<option value="standard" selected>'));
    for (const legacy of ['experimental_v2', 'kaggle_otd', 'kaggle_olive_v1',
        'btnExperimentalTreeDetect', 'btnExperimentalOliveDetect', 'btnExperimentalDroneV2Detect']) {
        assert.equal(workspaceMarkup.includes(legacy), false, `Legacy model control ${legacy} should be removed`);
    }

    assert.ok(html.includes('id="videoPlayer" src="demo_drone_flight.mp4" class="w-full h-full object-contain"'));
    assert.ok(html.includes('id="imageViewerImg" src="demo_drone_orthophoto.jpg" class="w-full h-full object-contain select-none"'));
    assert.ok(html.includes('let imageRoiPoints = [];'), 'Drone image should not trace ROI points by default');
    assert.ok(html.includes('let videoRoiPoints = [];'), 'Drone video should not trace ROI points by default');
    assert.equal(imageViewerMarkup.includes('meknesSampleSelect'), false);

    const { context, element } = app(async () => response(200, {}));
    context.redrawImageCanvas = () => {};
    context.redrawVideoCanvas = () => {};
    context.initMap = () => {};
    element('videoPlayer').paused = true;
    element('videoPlayer').pause = () => {};
    vm.runInContext(source('switchTab'), context);
    context.switchTab('UPLOAD_IMAGE');
    assert.equal(element('imageExperimentalPanel').classList.contains('hidden'), false);
    assert.equal(element('imageDetectorControls').classList.contains('hidden'), false);
    assert.equal(element('videoPlayControls').classList.contains('hidden'), true);
    context.switchTab('UPLOAD_VIDEO');
    assert.equal(element('imageExperimentalPanel').classList.contains('hidden'), true);
    assert.equal(element('imageDetectorControls').classList.contains('hidden'), true);
    assert.equal(element('videoPlayControls').classList.contains('hidden'), false);
});

test('image analysis forwards latest Kaggle V3 standard detector with full-res and ROI', async () => {
    const calls = [];
    const { context, element } = app(async (url, options) => {
        calls.push({ url, options });
        return response(200, {
            analysisStatus: 'COMPLETE',
            trees: [{ id: 1, x: 0.2, y: 0.2, w: 0.05, h: 0.05, health: 'SAIN', color: '#00e676', conf: 0.9 }],
            totalTrees: 1,
            model: { version: 'kaggle-v3-multisite-yolo11s-9df614be0287', imageWarning: 'Kaggle V3 Unifié' },
            inferenceTimeMs: 420
        });
    });
    context.currentActiveTab = 'UPLOAD_IMAGE';
    element('imageDetector').value = 'standard';
    element('imageViewerImg').naturalWidth = 5472;
    element('imageViewerImg').naturalHeight = 3648;
    element('imageViewerImg').src = 'data:image/jpeg;base64,fullres';
    context.imageRoiPoints = [{ x: 0.1, y: 0.1 }, { x: 0.9, y: 0.1 }, { x: 0.9, y: 0.9 }];
    await context.runImageAnalysis();
    const sentBody = JSON.parse(calls[0].options.body);
    assert.equal(sentBody.detector, 'standard');
    assert.equal(sentBody.image_base64, 'data:image/jpeg;base64,fullres');
    assert.equal(sentBody.roi_points.length, 3);
    assert.equal(context.imageDetectedTrees.length, 1);
    assert.match(element('resSubtitle').textContent, /Kaggle V3 Unifié/);
});

test('every sidebar menu item switches cleanly to unobstructed docked panels or full-page views', () => {
    const { context, element } = app(async () => response(200, {
        drone: { version: 'fixture' }, satellite: { version: 'fixture' }
    }));
    context.redrawImageCanvas = () => {};
    context.redrawVideoCanvas = () => {};
    context.initMap = () => {};
    context.fitCurrentParcelBounds = () => {};
    context.isMapExpanded = false;
    context.currentSidebarSection = 'DASHBOARD';
    element('videoPlayer').paused = true;
    element('videoPlayer').pause = () => {};
    for (const fn of ['syncSidebarNavHighlight', 'setDockedPanelsVisibility',
        'renderReportsInventoryTable', 'switchTab', 'handleSidebarNav']) {
        vm.runInContext(source(fn), context);
    }

    context.handleSidebarNav('ANALYSE');
    assert.equal(element('workspaceSplitView').classList.contains('hidden'), false);
    assert.equal(element('workspaceFullPages').classList.contains('hidden'), true);
    assert.equal(element('dockedPanelAnalyse').classList.contains('hidden'), false);
    assert.equal(element('dockedPanelParcelles').classList.contains('hidden'), true);
    assert.equal(element('dockedPanelDrone').classList.contains('hidden'), true);
    assert.equal(element('navBtnAnalyse').classList.contains('sidebar-nav-active'), true);

    context.handleSidebarNav('PARCELLES');
    assert.equal(element('workspaceSplitView').classList.contains('hidden'), false);
    assert.equal(element('dockedPanelParcelles').classList.contains('hidden'), false);
    assert.equal(element('dockedPanelAnalyse').classList.contains('hidden'), true);

    context.switchTab('MAP_GOOGLE');
    assert.equal(context.currentActiveTab, 'MAP_GOOGLE');
    assert.equal(element('mapParcelQuickTools').classList.contains('map-overlay-hidden'), false);
    assert.equal(element('workspaceSplitView').classList.contains('hidden'), false);

    context.handleSidebarNav('DRONE');
    assert.equal(context.currentActiveTab, 'UPLOAD_IMAGE');
    assert.equal(element('workspaceSplitView').classList.contains('hidden'), false);
    assert.equal(element('dockedPanelDrone').classList.contains('hidden'), false);
    assert.equal(element('imageDetectorControls').classList.contains('hidden'), false);
    assert.equal(element('videoPlayControls').classList.contains('hidden'), true);
    assert.equal(element('miniMapContainer').classList.contains('map-overlay-hidden'), true);
    assert.equal(element('floatingMapControls').classList.contains('map-overlay-hidden'), true);
    assert.equal(element('droneQuickModePills').classList.contains('map-overlay-hidden'), false);
    assert.equal(element('navBtnDrone').classList.contains('sidebar-nav-active'), true);

    context.handleSidebarNav('VIDEO');
    assert.equal(context.currentActiveTab, 'UPLOAD_VIDEO');
    assert.equal(element('workspaceSplitView').classList.contains('hidden'), false);
    assert.equal(element('dockedPanelDrone').classList.contains('hidden'), false);
    assert.equal(element('imageDetectorControls').classList.contains('hidden'), true);
    assert.equal(element('videoPlayControls').classList.contains('hidden'), false);
    assert.equal(element('navBtnVideo').classList.contains('sidebar-nav-active'), true);

    context.switchTab('MAP_OSM');
    assert.equal(context.currentActiveTab, 'MAP_OSM');
    assert.equal(element('workspaceSplitView').classList.contains('hidden'), false);
    assert.equal(element('miniMapContainer').classList.contains('map-overlay-hidden'), false);

    context.handleSidebarNav('RAPPORTS');
    assert.equal(element('workspaceSplitView').classList.contains('hidden'), true);
    assert.equal(element('workspaceFullPages').classList.contains('hidden'), false);
    assert.equal(element('fullPageRapports').classList.contains('hidden'), false);
    assert.equal(element('fullPageParametres').classList.contains('hidden'), true);

    context.handleSidebarNav('PARAMETRES');
    assert.equal(element('workspaceSplitView').classList.contains('hidden'), true);
    assert.equal(element('fullPageParametres').classList.contains('hidden'), false);
    assert.equal(element('fullPageRapports').classList.contains('hidden'), true);

    context.handleSidebarNav('AIDE');
    assert.equal(element('workspaceSplitView').classList.contains('hidden'), true);
    assert.equal(element('fullPageAide').classList.contains('hidden'), false);
    assert.equal(element('navBtnAide').classList.contains('sidebar-nav-active'), true);

    context.handleSidebarNav('DASHBOARD');
    assert.equal(context.currentActiveTab, 'MAP_SAT');
    assert.equal(element('workspaceSplitView').classList.contains('hidden'), false);
    assert.equal(element('workspaceFullPages').classList.contains('hidden'), true);
    assert.equal(element('dockedPanelAnalyse').classList.contains('hidden'), true);
    assert.equal(element('dockedPanelParcelles').classList.contains('hidden'), true);
    assert.equal(element('dockedPanelDrone').classList.contains('hidden'), true);
    assert.equal(element('navBtnDashboard').classList.contains('sidebar-nav-active'), true);
});

test('expanded map takes full viewport page and parcel vertices support tracing, removing and resetting', () => {
    const { context, element } = app(async () => response(200, {}));
    const bodyClasses = new Set();
    context.document.body = {
        classList: {
            toggle(name, force) {
                const next = typeof force === 'boolean' ? force : !bodyClasses.has(name);
                if (next) bodyClasses.add(name); else bodyClasses.delete(name);
                return next;
            },
            contains: name => bodyClasses.has(name),
        },
    };
    context.isMapExpanded = false;
    context.isDrawing6PointsMode = false;
    context.drawing6PointsBuffer = [];
    context.isAnalysisCompleted = false;
    context.DEFAULT_VERTICES = [
        { id: 'S1', lat: 31.6345, lng: -7.9652 },
        { id: 'S2', lat: 31.6348, lng: -7.9647 },
        { id: 'S3', lat: 31.6340, lng: -7.9642 },
        { id: 'S4', lat: 31.6331, lng: -7.9639 },
        { id: 'S5', lat: 31.6328, lng: -7.9665 },
        { id: 'S6', lat: 31.6338, lng: -7.9668 },
    ];
    context.currentVertices = [...context.DEFAULT_VERTICES];
    context.renderLeafletVertices = () => {};
    context.filterTreesInCurrentSurface = () => {};
    context.fitCurrentParcelBounds = () => {};
    context.showPreAnalysisState = () => {};
    context.showToastNotification = () => {};
    context.miniMap = null;
    for (const fn of ['toggleExpandedMap', 'removeParcelVertex', 'clearParcelPolygon', 'resetParcelPolygon']) {
        vm.runInContext(source(fn), context);
    }

    context.toggleExpandedMap();
    assert.equal(context.isMapExpanded, true);
    assert.equal(bodyClasses.has('olive-map-fullscreen'), true);
    assert.equal(element('mapRightWorkspace').classList.contains('map-fullscreen-page'), true);
    assert.equal(element('btnFullscreenAnalyze').classList.contains('hidden'), false);
    assert.match(element('btnExpandMap').textContent, /Réduire/);

    context.toggleExpandedMap();
    assert.equal(context.isMapExpanded, false);
    assert.equal(bodyClasses.has('olive-map-fullscreen'), false);
    assert.equal(element('mapRightWorkspace').classList.contains('map-fullscreen-page'), false);
    assert.equal(element('btnFullscreenAnalyze').classList.contains('hidden'), true);

    context.removeParcelVertex(2);
    assert.equal(context.currentVertices.length, 5);
    assert.deepEqual(context.currentVertices.map(v => v.id), ['S1', 'S2', 'S3', 'S4', 'S5']);

    context.clearParcelPolygon();
    assert.equal(context.currentVertices.length, 0);

    context.resetParcelPolygon();
    assert.equal(context.currentVertices.length, 6);
});

test('Aide view renders verified satellite and drone model metrics and reports unavailable domains honestly', async () => {
    const sampleModels = {
        satellite: {
            version: 'sat-v2-multisource-yolo11s-test',
            architecture: 'yolo11s',
            weights_sha256: '7b2ceac0490bf3c2484a5ee61e7deaab319ed4ce18d606e103bb466e1e7af98f',
            inference: { conf: 0.07, target_gsd_m: 0.1, nms_iou: 0.5 },
            training: {
                multi_domain_validation: {
                    best_epoch: 131, epochs_completed: 140,
                    best_map50: 0.9134, best_map50_95: 0.6009,
                    best_precision: 0.9081, best_recall: 0.8482, best_f1: 0.8771
                }
            }
        },
        drone: {
            version: 'kaggle-v3-multisite-yolo11s-test',
            architecture: 'yolo11s',
            weights_sha256: '9df614be028739c51a2b4fbb200898a80b504e659070a2c35787e5b2963589ee',
            AP50: 0.8598, 'mAP50-95': 0.573, precision: 0.8473, recall: 0.777, F1: 0.8106,
            count_MAE_per_scene: 1.45, negative_FP_per_scene: 0.0, scenes: 572, objects: 4641,
            meknes_val_tile1440: { AP50: 0.9544, F1: 0.8857, scenes: 3 },
            meknes_sim_video_frames: { AP50: 0.9598, F1: 0.9261, scenes: 183 },
            warning: 'Santé = proxy RGB.'
        }
    };
    const { context, element } = app(async () => response(200, sampleModels));
    vm.runInContext(source('renderAideModelMetrics'), context);

    await context.loadVerifiedModelMetrics(true);
    const gridHtml = element('aideModelMetricsGrid').innerHTML;
    assert.match(gridHtml, /sat-v2-multisource-yolo11s-test/);
    assert.match(gridHtml, /91\.3%/);
    assert.match(gridHtml, /kaggle-v3-multisite-yolo11s-test/);
    assert.match(gridHtml, /86\.0%/);
    assert.match(gridHtml, /95\.4%/);
    assert.match(element('aideModelsStatusBadge').textContent, /Satellite: Vérifié · Drone: Vérifié/);

    context.renderAideModelMetrics({ satellite: { status: 'MODEL_UNAVAILABLE', error: 'Missing weights' }, drone: sampleModels.drone });
    assert.match(element('aideModelMetricsGrid').innerHTML, /Missing weights/);
    assert.match(element('aideModelsStatusBadge').textContent, /Satellite: Indisp\./);
});
