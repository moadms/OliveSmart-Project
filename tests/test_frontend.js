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

test('two-column layout puts options and diagnostics in left side menu, right side takes full map, and keeps latest Kaggle models only', () => {
    const sidebarStart = html.indexOf('id="dashboardSidebar"');
    const sidebarEnd = html.indexOf('</nav>', sidebarStart);
    const mapStart = html.indexOf('id="mapRightWorkspace"');
    const imgStart = html.indexOf('id="imageUploadContainer"');
    const imgEnd = html.indexOf('id="videoUploadContainer"', imgStart);
    assert.ok(sidebarStart > 0 && sidebarEnd > sidebarStart);
    assert.ok(mapStart > sidebarEnd);
    assert.ok(html.includes('<aside') === false, 'Right-hand aside should be merged into left side menu');
    const sidebarMarkup = html.slice(sidebarStart, sidebarEnd);
    const rightWorkspaceMarkup = html.slice(mapStart);
    const imageViewerMarkup = html.slice(imgStart, imgEnd);

    for (const id of ['btnAnalyzeYolo', 'resultsCard', 'treeDetailContainer',
        'tabMapSat', 'tabUploadImage', 'tabUploadVideo', 'imageExperimentalPanel',
        'imageDetectorControls', 'imageDetector', 'videoDetector',
        'meknesSampleSelect', 'otdSampleSelect', 'btnLoadOtdSample']) {
        assert.ok(sidebarMarkup.includes(`id="${id}"`), `Missing ${id} in dashboardSidebar`);
    }
    for (const mapId of ['leafletMap', 'imageUploadContainer', 'videoUploadContainer', 'yoloHdContainer']) {
        assert.ok(rightWorkspaceMarkup.includes(`id="${mapId}"`), `Missing ${mapId} in mapRightWorkspace`);
    }

    // Only latest Kaggle Drone V3 model selectable; legacy model versions removed from UI
    const imgSelMarkup = sidebarMarkup.slice(sidebarMarkup.indexOf('id="imageDetector"'), sidebarMarkup.indexOf('</select>', sidebarMarkup.indexOf('id="imageDetector"')));
    const vidSelMarkup = sidebarMarkup.slice(sidebarMarkup.indexOf('id="videoDetector"'), sidebarMarkup.indexOf('</select>', sidebarMarkup.indexOf('id="videoDetector"')));
    assert.ok(imgSelMarkup.includes('<option value="standard" selected>'));
    assert.ok(vidSelMarkup.includes('<option value="standard" selected>'));
    for (const legacy of ['experimental_v2', 'kaggle_otd', 'kaggle_olive_v1',
        'btnExperimentalTreeDetect', 'btnExperimentalOliveDetect', 'btnExperimentalDroneV2Detect']) {
        assert.equal(sidebarMarkup.includes(legacy), false, `Legacy model control ${legacy} should be removed`);
    }

    assert.ok(html.includes('id="videoPlayer" src="demo_drone_flight.mp4" class="w-full h-full object-contain"'));
    assert.ok(html.includes('id="imageViewerImg" src="demo_drone_orthophoto.jpg" class="w-full h-full object-contain select-none"'));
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
