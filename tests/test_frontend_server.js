const assert = require('node:assert/strict');
const http = require('node:http');
const { test } = require('node:test');
const { createServer } = require('../frontend-react/server');

async function listen(t, server) {
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    t.after(() => new Promise(resolve => {
        server.close(resolve);
        server.closeAllConnections();
    }));
    return `http://127.0.0.1:${server.address().port}`;
}

test('experimental requests forward to Spring without credentials and preserve its errors', async t => {
    let forwarded;
    const gatewayUrl = await listen(t, http.createServer((req, res) => {
        let body = '';
        req.on('data', chunk => { body += chunk; });
        req.on('end', () => {
            forwarded = { url: req.url, body, cookie: req.headers.cookie, authorization: req.headers.authorization };
            res.writeHead(503, { 'Content-Type': 'application/problem+json' });
            res.end(JSON.stringify({ detail: 'weights missing', code: 'MODEL_UNAVAILABLE', analysisStatus: 'NOT_ANALYZED' }));
        });
    }));
    const origin = await listen(t, createServer({ gatewayUrl }));
    const result = await fetch(origin + '/api/v1/experimental/tree-detection', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Cookie: 'fixture', Authorization: 'fixture' },
        body: JSON.stringify({ image_base64: 'fixture-image' })
    });
    assert.equal(result.status, 503);
    assert.equal((await result.json()).code, 'MODEL_UNAVAILABLE');
    assert.deepEqual(forwarded, {
        url: '/api/v1/experimental/tree-detection', body: '{"image_base64":"fixture-image"}',
        cookie: undefined, authorization: undefined
    });
});

test('proxy forwards metadata, rejects unknown routes and unsupported methods', async t => {
    let calls = 0;
    const gatewayUrl = await listen(t, http.createServer((_req, res) => {
        calls++;
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end('{"class_name":"tree","class_is_verified_olive":false}');
    }));
    const origin = await listen(t, createServer({ gatewayUrl }));
    const metadata = await fetch(origin + '/api/v1/experimental/tree-model');
    assert.equal((await metadata.json()).class_name, 'tree');
    const wrongMethod = await fetch(origin + '/api/v1/experimental/tree-detection');
    assert.equal(wrongMethod.status, 405);
    assert.equal(wrongMethod.headers.get('allow'), 'POST');
    const missing = await fetch(origin + '/api/v1/not-a-route');
    assert.equal(missing.status, 404);
    assert.equal((await missing.json()).analysisStatus, 'NOT_ANALYZED');
    assert.equal(calls, 1);
});

test('experimental olive routes are proxied and only whitelisted validation photos are served', async t => {
    const urls = [];
    const gatewayUrl = await listen(t, http.createServer((req, res) => {
        urls.push(`${req.method} ${req.url}`);
        req.resume();
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end('{"class_name":"Olive_Tree"}');
    }));
    const origin = await listen(t, createServer({ gatewayUrl }));
    assert.equal((await (await fetch(origin + '/api/v1/experimental/olive-model')).json()).class_name, 'Olive_Tree');
    const detection = await fetch(origin + '/api/v1/experimental/olive-detection', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{"image_base64":"x"}'
    });
    assert.equal(detection.status, 200);
    assert.equal((await (await fetch(origin + '/api/v1/experimental/drone-v2-model')).json()).class_name,
        'Olive_Tree');
    const v2Detection = await fetch(origin + '/api/v1/experimental/drone-v2-detection', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{"image_base64":"x"}'
    });
    assert.equal(v2Detection.status, 200);
    assert.deepEqual(urls, [
        'GET /api/v1/experimental/olive-model',
        'POST /api/v1/experimental/olive-detection',
        'GET /api/v1/experimental/drone-v2-model',
        'POST /api/v1/experimental/drone-v2-detection'
    ]);
    for (const meknesName of ['DJI_0384.JPG', 'DJI_0385.JPG', 'DJI_0386.JPG']) {
        const sample = await fetch(origin + '/samples/meknes/' + meknesName);
        assert.equal(sample.status, 200, `Expected bundled Meknes sample ${meknesName}`);
        assert.equal(sample.headers.get('content-type'), 'image/jpeg');
    }
    const other = await fetch(origin + '/samples/meknes/DJI_0364.JPG');
    assert.notEqual(other.headers.get('content-type'), 'image/jpeg');
    for (const otdName of [
        'DJI_20240525115530_0005.jpg',
        'DJI_20240525115810_0055.jpg',
        'DJI_20240525124207_0078.jpg',
        'DJI_20240525130520_0074.jpg'
    ]) {
        const otd = await fetch(origin + '/samples/otd/' + otdName);
        assert.equal(otd.status, 200, `Expected bundled OTD sample ${otdName}`);
        assert.equal(otd.headers.get('content-type'), 'image/jpeg');
    }
    const unlistedOtd = await fetch(origin + '/samples/otd/unknown_secret.jpg');
    assert.notEqual(unlistedOtd.headers.get('content-type'), 'image/jpeg');
});

test('unreachable or stalled gateways return an explicit failure, never static HTML', async t => {
    const closedServer = http.createServer();
    const closedUrl = await listen(t, closedServer);
    await new Promise(resolve => closedServer.close(resolve));
    const offline = await listen(t, createServer({ gatewayUrl: closedUrl }));
    const failed = await fetch(offline + '/api/v1/experimental/tree-model');
    assert.equal(failed.status, 503);
    assert.equal((await failed.json()).analysisStatus, 'NOT_ANALYZED');

    const stalledUrl = await listen(t, http.createServer(() => {}));
    const timed = await listen(t, createServer({ gatewayUrl: stalledUrl, proxyTimeoutMs: 30 }));
    const timeout = await fetch(timed + '/api/v1/experimental/tree-model');
    assert.equal(timeout.status, 504);
    assert.match((await timeout.json()).detail, /timed out/);
});

test('payloads above 16 MiB are rejected before reaching Spring', async t => {
    let forwarded = false;
    const gatewayUrl = await listen(t, http.createServer((_req, res) => {
        forwarded = true;
        res.end('{}');
    }));
    const origin = await listen(t, createServer({ gatewayUrl }));
    const result = await new Promise((resolve, reject) => {
        const request = http.request(origin + '/api/v1/experimental/tree-detection', {
            method: 'POST', headers: { 'Content-Length': 16 * 1024 * 1024 + 1 }
        }, response => {
            let body = '';
            response.on('data', chunk => { body += chunk; });
            response.on('end', () => {
                resolve({ status: response.statusCode, body: JSON.parse(body) });
                request.destroy();
            });
        });
        request.on('error', reject);
        request.end();
    });
    assert.equal(result.status, 413);
    assert.equal(result.body.analysisStatus, 'NOT_ANALYZED');
    assert.equal(forwarded, false);
});

test('auth gate protects /api/v1 routes when enabled and issues signed session cookie on login', async t => {
    const gatewayUrl = await listen(t, http.createServer((_req, res) => {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end('{"class_name":"Olive_Tree"}');
    }));
    const origin = await listen(t, createServer({
        gatewayUrl,
        authEnabled: true,
        authUser: 'olive-admin',
        authPassword: 'SecretPassword123!',
        sessionSecret: 'test-secret-key'
    }));

    const statusBefore = await (await fetch(origin + '/api/auth/status')).json();
    assert.deepEqual(statusBefore, { authEnabled: true, authenticated: false, user: null });

    const unauth = await fetch(origin + '/api/v1/experimental/olive-model');
    assert.equal(unauth.status, 401);

    const badLogin = await fetch(origin + '/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username: 'olive-admin', password: 'wrong' })
    });
    assert.equal(badLogin.status, 401);

    const goodLogin = await fetch(origin + '/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username: 'olive-admin', password: 'SecretPassword123!' })
    });
    assert.equal(goodLogin.status, 200);
    const cookie = goodLogin.headers.get('set-cookie').split(';')[0];
    assert.match(cookie, /^olivesmart_session=/);

    const authedApi = await fetch(origin + '/api/v1/experimental/olive-model', {
        headers: { Cookie: cookie }
    });
    assert.equal(authedApi.status, 200);
    assert.equal((await authedApi.json()).class_name, 'Olive_Tree');

    const logout = await fetch(origin + '/api/auth/logout', { method: 'POST', headers: { Cookie: cookie } });
    assert.equal(logout.status, 200);
    assert.equal((await logout.json()).authenticated, false);
});
