const http = require('http');
const https = require('https');
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');
const crypto = require('crypto');

const PORT = Number(process.env.PORT || 3000);
const PUBLIC_DIR = __dirname;

const MIME_TYPES = {
    '.html': 'text/html; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.json': 'application/json; charset=utf-8',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.svg': 'image/svg+xml',
    '.mp4': 'video/mp4',
    '.webm': 'video/webm'
};

const NOTEBOOKS = new Set(['OliveSmart_reliable_colab.ipynb', 'OliveSmart_experiments_colab.ipynb', 'OliveSmart_drone_v3_kaggle.ipynb']);
// Meknès validation photos (OliveTreeCrownsDb v3, CC BY 4.0) & curated OTD scenes (bundled in samples/ or local dataset_extracted/).
const MEKNES_SAMPLES = new Set(['DJI_0384.JPG', 'DJI_0385.JPG', 'DJI_0386.JPG']);
const BUNDLED_MEKNES_DIR = path.join(PUBLIC_DIR, 'samples', 'meknes');
const MEKNES_SAMPLE_DIR = path.join(PUBLIC_DIR, '..', 'dataset_extracted', 'training_sources', 'Meknes_1x1', 'images');
const BUNDLED_OTD_DIR = path.join(PUBLIC_DIR, 'samples', 'otd');
const OTD_SAMPLES = new Map([
    ['DJI_20240525115530_0005.jpg', path.join(PUBLIC_DIR, '..', 'dataset_extracted', 'training_sources', 'OTD', 'valid', 'valid', 'images', 'DJI_20240525115530_0005.jpg')],
    ['DJI_20240525115810_0055.jpg', path.join(PUBLIC_DIR, '..', 'dataset_extracted', 'training_sources', 'OTD', 'valid', 'valid', 'images', 'DJI_20240525115810_0055.jpg')],
    ['DJI_20240525124207_0078.jpg', path.join(PUBLIC_DIR, '..', 'dataset_extracted', 'training_sources', 'OTD', 'test', 'test', 'images', 'DJI_20240525124207_0078.jpg')],
    ['DJI_20240525130520_0074.jpg', path.join(PUBLIC_DIR, '..', 'dataset_extracted', 'training_sources', 'OTD', 'test', 'test', 'images', 'DJI_20240525130520_0074.jpg')]
]);

function resolveSamplePath(bundledPath, fallbackPath) {
    return fs.existsSync(bundledPath) ? bundledPath : fallbackPath;
}
const API_ROUTES = new Map([
    ['/api/v1/experimental/tree-model', 'GET'],
    ['/api/v1/experimental/tree-detection', 'POST'],
    ['/api/v1/experimental/olive-model', 'GET'],
    ['/api/v1/experimental/olive-detection', 'POST'],
    ['/api/v1/experimental/drone-v2-model', 'GET'],
    ['/api/v1/experimental/drone-v2-detection', 'POST'],
    ['/api/v1/parcelles/analyser', 'POST'],
    ['/api/v1/parcelles/analyser-async', 'POST'],
    ['/api/v1/parcelles/metriques-modele', 'GET'],
    ['/api/v1/parcelles/transport-status', 'GET'],
    ['/api/v1/parcelles/historique', 'GET'],
    ['/api/v1/parcelles/historique/save', 'POST']
]);
const AI_ROUTES = new Map([
    ['/api/v1/analyze-image', 'POST'],
    ['/api/v1/track-video-frame', 'POST'],
    ['/api/v1/reset-video-tracker', 'POST'],
    ['/api/v1/analyze-parcel', 'POST'],
    ['/api/v1/model-metrics', 'GET']
]);
const MAX_API_BYTES = 16 * 1024 * 1024;
const MAX_AUTH_BYTES = 8192;
const SESSION_COOKIE_NAME = 'olivesmart_session';
const SESSION_TTL_MS = 12 * 60 * 60 * 1000;
const MAX_CACHE_BYTES = 4 * 1024 * 1024;
const MAX_CACHE_ENTRIES = 24;
const COMPRESSIBLE_EXTS = new Set(['.html', '.js', '.css', '.json', '.svg']);

function safeEqual(a, b) {
    const hashA = crypto.createHash('sha256').update(String(a || '')).digest();
    const hashB = crypto.createHash('sha256').update(String(b || '')).digest();
    return crypto.timingSafeEqual(hashA, hashB);
}

function signSessionToken(username, secret, ttlMs = SESSION_TTL_MS) {
    const payload = Buffer.from(JSON.stringify({ u: username, exp: Date.now() + ttlMs }), 'utf8').toString('base64url');
    const sig = crypto.createHmac('sha256', secret).update(payload).digest('base64url');
    return `${payload}.${sig}`;
}

function verifySessionToken(token, secret) {
    if (!token || typeof token !== 'string') return null;
    const dot = token.indexOf('.');
    if (dot <= 0) return null;
    const payload = token.slice(0, dot);
    const sig = token.slice(dot + 1);
    const expectedSig = crypto.createHmac('sha256', secret).update(payload).digest('base64url');
    if (sig.length !== expectedSig.length || !crypto.timingSafeEqual(Buffer.from(sig), Buffer.from(expectedSig))) {
        return null;
    }
    try {
        const data = JSON.parse(Buffer.from(payload, 'base64url').toString('utf8'));
        if (!data || typeof data.u !== 'string' || typeof data.exp !== 'number' || Date.now() > data.exp) {
            return null;
        }
        return data.u;
    } catch (_err) {
        return null;
    }
}

function parseCookies(req) {
    const header = req.headers.cookie;
    const out = {};
    if (!header) return out;
    for (const part of header.split(';')) {
        const idx = part.indexOf('=');
        if (idx > 0) {
            const key = part.slice(0, idx).trim();
            const val = part.slice(idx + 1).trim();
            if (key) out[key] = decodeURIComponent(val);
        }
    }
    return out;
}

function sendJson(res, status, data, extraHeaders = {}) {
    const body = Buffer.from(JSON.stringify(data), 'utf8');
    res.writeHead(status, {
        'Content-Type': 'application/json; charset=utf-8',
        'Content-Length': body.length,
        'Cache-Control': 'no-store',
        ...extraHeaders
    });
    res.end(body);
}

function readJsonBody(req, maxBytes = MAX_AUTH_BYTES) {
    return new Promise((resolve, reject) => {
        const chunks = [];
        let total = 0;
        req.on('data', chunk => {
            total += chunk.length;
            if (total > maxBytes) {
                reject(new Error('PAYLOAD_TOO_LARGE'));
                req.destroy();
                return;
            }
            chunks.push(chunk);
        });
        req.on('end', () => {
            try {
                const raw = Buffer.concat(chunks).toString('utf8');
                resolve(raw ? JSON.parse(raw) : {});
            } catch (_err) {
                reject(new Error('INVALID_JSON'));
            }
        });
        req.on('error', reject);
    });
}

function resolveApiMethod(reqPath) {
    if (API_ROUTES.has(reqPath)) return API_ROUTES.get(reqPath);
    if (AI_ROUTES.has(reqPath)) return AI_ROUTES.get(reqPath);
    if (/^\/api\/v1\/parcelles\/jobs\/[A-Za-z0-9-]+$/.test(reqPath)) return 'GET';
    return null;
}

function problem(res, status, detail) {
    if (res.destroyed || res.writableEnded) return;
    if (res.headersSent) {
        res.destroy();
        return;
    }
    res.writeHead(status, {
        'Content-Type': 'application/problem+json',
        'Cache-Control': 'no-store'
    });
    res.end(JSON.stringify({ status, detail, analysisStatus: 'NOT_ANALYZED' }));
}

function acceptsGzip(req) {
    return /\bgzip\b/i.test(String(req.headers['accept-encoding'] || ''));
}

function sendCachedStatic(req, res, entry, contentType, ext, extraHeaders, startedNs) {
    const durationMs = Number(process.hrtime.bigint() - startedNs) / 1e6;
    const serverTiming = `static;dur=${durationMs.toFixed(1)}`;
    const cacheControl = ext === '.html' ? 'no-cache' : 'public, max-age=86400';

    if (req.headers['if-none-match'] === entry.etag) {
        const headers304 = {
            'ETag': entry.etag,
            'Cache-Control': cacheControl,
            'Access-Control-Allow-Origin': '*',
            'Server-Timing': serverTiming,
            ...extraHeaders
        };
        res.writeHead(304, headers304);
        res.end();
        return;
    }

    const useGzip = Boolean(entry.gz) && acceptsGzip(req);
    const body = useGzip ? entry.gz : entry.raw;
    const headers = {
        'Content-Type': contentType,
        'Content-Length': body.length,
        'Accept-Ranges': 'bytes',
        'Cache-Control': cacheControl,
        'ETag': entry.etag,
        'Access-Control-Allow-Origin': '*',
        'Server-Timing': serverTiming,
        ...extraHeaders
    };
    if (entry.gz) {
        headers['Vary'] = 'Accept-Encoding';
        if (useGzip) headers['Content-Encoding'] = 'gzip';
    }
    res.writeHead(200, headers);
    res.end(body);
}

function proxyApi(req, res, reqPath, gateway, timeoutMs, upstreamAgent) {
    const method = resolveApiMethod(reqPath);
    if (!method) return problem(res, 404, 'Unknown API route');
    if (req.method !== method) {
        res.setHeader('Allow', method);
        return problem(res, 405, 'Method not allowed');
    }
    if (Number(req.headers['content-length'] || 0) > MAX_API_BYTES) {
        req.resume();
        return problem(res, 413, 'Image request exceeds 16 MiB');
    }
    const startedNs = process.hrtime.bigint();
    const transport = gateway.protocol === 'https:' ? https : http;
    const upstreamHeaders = {
        'Accept': 'application/json',
        'Content-Type': req.headers['content-type'] || 'application/json'
    };
    if (req.headers['content-length']) {
        upstreamHeaders['Content-Length'] = req.headers['content-length'];
    }
    if (acceptsGzip(req)) {
        upstreamHeaders['Accept-Encoding'] = 'gzip';
    }
    const upstream = transport.request(new URL(reqPath, gateway), {
        method,
        agent: upstreamAgent,
        headers: upstreamHeaders
    }, response => {
        if (res.destroyed || res.writableEnded) {
            response.destroy();
            return;
        }
        clearTimeout(timer);
        const gatewayMs = Number(process.hrtime.bigint() - startedNs) / 1e6;
        const headers = {
            'Content-Type': response.headers['content-type'] || 'application/json',
            'Cache-Control': 'no-store'
        };
        if (response.headers['content-encoding']) {
            headers['Content-Encoding'] = response.headers['content-encoding'];
            headers['Vary'] = 'Accept-Encoding';
        }
        const upstreamTiming = response.headers['server-timing'];
        headers['Server-Timing'] = upstreamTiming
            ? `${upstreamTiming}, gateway-proxy;dur=${gatewayMs.toFixed(1)}`
            : `gateway-proxy;dur=${gatewayMs.toFixed(1)}`;
        res.writeHead(response.statusCode, headers);
        response.on('error', error => {
            console.error('Spring response interrupted:', error.message);
            res.destroy();
        });
        response.pipe(res);
    });
    const timer = setTimeout(() => {
        console.error('Spring gateway request timed out');
        problem(res, 504, 'Spring gateway request timed out');
        upstream.destroy();
    }, timeoutMs);
    upstream.on('error', error => {
        clearTimeout(timer);
        console.error('Spring gateway request failed:', error.message);
        problem(res, ['ECONNREFUSED', 'ENOTFOUND'].includes(error.code) ? 503 : 502,
            'Spring gateway unavailable');
    });
    res.on('close', () => {
        clearTimeout(timer);
        upstream.destroy();
    });
    req.on('aborted', () => upstream.destroy());
    let bytes = 0;
    req.on('data', chunk => {
        bytes += chunk.length;
        if (bytes > MAX_API_BYTES) {
            req.unpipe(upstream);
            problem(res, 413, 'Image request exceeds 16 MiB');
            upstream.destroy();
        }
    });
    req.pipe(upstream);
}

function createServer({ gatewayUrl = process.env.OLIVESMART_GATEWAY_URL || 'http://127.0.0.1:8080',
    aiEngineUrl = process.env.OLIVESMART_AI_URL || 'http://127.0.0.1:8000',
    proxyTimeoutMs = 185000,
    authEnabled = process.env.OLIVESMART_AUTH_ENABLED === 'true' || process.env.OLIVESMART_AUTH_ENABLED === '1',
    authUser = process.env.OLIVESMART_AUTH_USER || 'admin',
    authPassword = process.env.OLIVESMART_AUTH_PASSWORD || 'OliveSmart2026!',
    sessionSecret = process.env.OLIVESMART_AUTH_SECRET || crypto.randomBytes(32).toString('hex') } = {}) {
    const gateway = new URL(gatewayUrl);
    if (!['http:', 'https:'].includes(gateway.protocol)) {
        throw new Error('OLIVESMART_GATEWAY_URL must use HTTP or HTTPS');
    }
    const aiEngine = new URL(aiEngineUrl);
    if (!['http:', 'https:'].includes(aiEngine.protocol)) {
        throw new Error('OLIVESMART_AI_URL must use HTTP or HTTPS');
    }
    const agentOptions = { keepAlive: true, keepAliveMsecs: 30000, maxSockets: 32, maxFreeSockets: 8 };
    const upstreamAgent = gateway.protocol === 'https:'
        ? new https.Agent(agentOptions)
        : new http.Agent(agentOptions);
    const aiAgent = aiEngine.protocol === 'https:'
        ? new https.Agent(agentOptions)
        : new http.Agent(agentOptions);
    const staticCache = new Map();

    const readAndServeStatic = (req, res, filePath, stat, ext, contentType, extraHeaders, startedNs) => {
        const cached = staticCache.get(filePath);
        if (cached && cached.mtimeMs === stat.mtimeMs && cached.size === stat.size) {
            sendCachedStatic(req, res, cached, contentType, ext, extraHeaders, startedNs);
            return;
        }
        fs.readFile(filePath, (err, content) => {
            if (err) {
                res.writeHead(500);
                res.end(`Erreur serveur: ${err.code}`);
                return;
            }
            const etag = `"${stat.size.toString(16)}-${Math.round(stat.mtimeMs).toString(16)}"`;
            const gz = (COMPRESSIBLE_EXTS.has(ext) && content.length >= 1024)
                ? zlib.gzipSync(content, { level: 6 })
                : null;
            const entry = { mtimeMs: stat.mtimeMs, size: stat.size, etag, raw: content, gz };
            if (stat.size <= MAX_CACHE_BYTES) {
                if (staticCache.size >= MAX_CACHE_ENTRIES) {
                    const oldestKey = staticCache.keys().next().value;
                    staticCache.delete(oldestKey);
                }
                staticCache.set(filePath, entry);
            }
            sendCachedStatic(req, res, entry, contentType, ext, extraHeaders, startedNs);
        });
    };

    const server = http.createServer((req, res) => {
    const startedNs = process.hrtime.bigint();
    let reqPath = req.url === '/' ? '/index.html' : req.url.split('?')[0];
    if (reqPath === '/api/auth/status' && req.method === 'GET') {
        if (!authEnabled) {
            sendJson(res, 200, { authEnabled: false, authenticated: true, user: null });
            return;
        }
        const cookies = parseCookies(req);
        const user = verifySessionToken(cookies[SESSION_COOKIE_NAME], sessionSecret);
        sendJson(res, 200, { authEnabled: true, authenticated: Boolean(user), user: user || null });
        return;
    }
    if (reqPath === '/api/auth/login' && req.method === 'POST') {
        if (!authEnabled) {
            sendJson(res, 200, { authEnabled: false, authenticated: true, user: null });
            return;
        }
        readJsonBody(req).then(body => {
            const username = typeof body.username === 'string' ? body.username.trim() : '';
            const password = typeof body.password === 'string' ? body.password : '';
            if (!safeEqual(username, authUser) || !safeEqual(password, authPassword)) {
                sendJson(res, 401, { detail: 'Identifiant ou mot de passe invalide', code: 'INVALID_CREDENTIALS' });
                return;
            }
            const token = signSessionToken(authUser, sessionSecret);
            const cookie = `${SESSION_COOKIE_NAME}=${encodeURIComponent(token)}; HttpOnly; SameSite=Lax; Path=/; Max-Age=${Math.floor(SESSION_TTL_MS / 1000)}`;
            sendJson(res, 200, { authEnabled: true, authenticated: true, user: authUser }, { 'Set-Cookie': cookie });
        }).catch(err => {
            const status = err && err.message === 'PAYLOAD_TOO_LARGE' ? 413 : 400;
            sendJson(res, status, { detail: 'Requête de connexion invalide' });
        });
        return;
    }
    if (reqPath === '/api/auth/logout' && req.method === 'POST') {
        const cookie = `${SESSION_COOKIE_NAME}=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0`;
        sendJson(res, 200, { authEnabled, authenticated: false, user: null }, { 'Set-Cookie': cookie });
        return;
    }
    if (reqPath.startsWith('/api/')) {
        if (authEnabled) {
            const cookies = parseCookies(req);
            const user = verifySessionToken(cookies[SESSION_COOKIE_NAME], sessionSecret);
            if (!user) {
                sendJson(res, 401, { detail: 'Authentification requise', code: 'UNAUTHORIZED', analysisStatus: 'NOT_ANALYZED' });
                return;
            }
        }
        const isAiRoute = AI_ROUTES.has(reqPath);
        proxyApi(req, res, reqPath, isAiRoute ? aiEngine : gateway, proxyTimeoutMs, isAiRoute ? aiAgent : upstreamAgent);
        return;
    }
    const notebookName = path.basename(reqPath);
    const isNotebook = reqPath === `/${notebookName}` && NOTEBOOKS.has(notebookName);
    const isSample = reqPath === `/samples/meknes/${notebookName}` && MEKNES_SAMPLES.has(notebookName);
    const isOtdSample = reqPath === `/samples/otd/${notebookName}` && OTD_SAMPLES.has(notebookName);
    const isUnlistedSample = reqPath.startsWith('/samples/') && !isSample && !isOtdSample;
    if (isUnlistedSample) {
        res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8', 'Cache-Control': 'no-store' });
        res.end('404 Sample Not Whitelisted');
        return;
    }
    const filePath = isNotebook
        ? path.join(PUBLIC_DIR, '..', 'notebooks', notebookName)
        : isSample ? resolveSamplePath(path.join(BUNDLED_MEKNES_DIR, notebookName), path.join(MEKNES_SAMPLE_DIR, notebookName))
            : isOtdSample ? resolveSamplePath(path.join(BUNDLED_OTD_DIR, notebookName), OTD_SAMPLES.get(notebookName))
                : path.join(PUBLIC_DIR, reqPath);
    const extraHeaders = isNotebook
        ? { 'Content-Disposition': `attachment; filename="${notebookName}"` }
        : {};
    const ext = path.extname(filePath).toLowerCase();
    const contentType = MIME_TYPES[ext] || 'application/octet-stream';

    fs.stat(filePath, (statErr, stat) => {
        if (statErr || !stat.isFile()) {
            if (statErr && statErr.code === 'ENOENT' && !isNotebook && !isSample && !isOtdSample) {
                const indexPath = path.join(PUBLIC_DIR, 'index.html');
                fs.stat(indexPath, (idxStatErr, idxStat) => {
                    if (idxStatErr || !idxStat.isFile()) {
                        res.writeHead(404, { 'Content-Type': 'text/plain' });
                        res.end('404 Not Found');
                        return;
                    }
                    readAndServeStatic(req, res, indexPath, idxStat, '.html', 'text/html; charset=utf-8', {}, startedNs);
                });
            } else {
                res.writeHead(statErr && statErr.code === 'ENOENT' ? 404 : 500);
                res.end(`Erreur serveur: ${statErr ? statErr.code : 'IO'}`);
            }
            return;
        }

        const totalSize = stat.size;
        const rangeHeader = req.headers.range;
        if (rangeHeader && (ext === '.mp4' || ext === '.webm')) {
            const parts = rangeHeader.replace(/bytes=/, '').split('-');
            const start = parseInt(parts[0], 10);
            const end = parts[1] ? parseInt(parts[1], 10) : totalSize - 1;
            if (isNaN(start) || isNaN(end) || start > end || end >= totalSize) {
                res.writeHead(416, { 'Content-Range': `bytes */${totalSize}` });
                res.end();
                return;
            }
            res.writeHead(206, {
                'Content-Range': `bytes ${start}-${end}/${totalSize}`,
                'Accept-Ranges': 'bytes',
                'Content-Length': end - start + 1,
                'Content-Type': contentType,
                'Cache-Control': 'public, max-age=86400',
                'Access-Control-Allow-Origin': '*'
            });
            fs.createReadStream(filePath, { start, end }).pipe(res);
            return;
        }

        readAndServeStatic(req, res, filePath, stat, ext, contentType, extraHeaders, startedNs);
    });
    });

    server.on('close', () => {
        upstreamAgent.destroy();
        aiAgent.destroy();
        staticCache.clear();
    });

    return server;
}

if (require.main === module) {
    createServer().listen(PORT, () => {
        console.log(`==================================================================`);
        console.log(`🚀 Frontend HTML/JS OliveSmart démarré sur : http://localhost:${PORT}`);
        console.log(`🔗 Passerelle Spring Boot : ${process.env.OLIVESMART_GATEWAY_URL || 'http://127.0.0.1:8080'}`);
        console.log(`==================================================================`);
    });
}

module.exports = { createServer };
