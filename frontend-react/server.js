const http = require('http');
const https = require('https');
const fs = require('fs');
const path = require('path');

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
// Meknès validation photos (OliveTreeCrownsDb v3, CC BY 4.0) & curated OTD scenes, served only if present locally.
const MEKNES_SAMPLES = new Set(['DJI_0384.JPG', 'DJI_0385.JPG', 'DJI_0386.JPG']);
const MEKNES_SAMPLE_DIR = path.join(PUBLIC_DIR, '..', 'dataset_extracted', 'training_sources', 'Meknes_1x1', 'images');
const OTD_SAMPLES = new Map([
    ['DJI_20240525115530_0005.jpg', path.join(PUBLIC_DIR, '..', 'dataset_extracted', 'training_sources', 'OTD', 'valid', 'valid', 'images', 'DJI_20240525115530_0005.jpg')],
    ['DJI_20240525115810_0055.jpg', path.join(PUBLIC_DIR, '..', 'dataset_extracted', 'training_sources', 'OTD', 'valid', 'valid', 'images', 'DJI_20240525115810_0055.jpg')],
    ['DJI_20240525124207_0078.jpg', path.join(PUBLIC_DIR, '..', 'dataset_extracted', 'training_sources', 'OTD', 'test', 'test', 'images', 'DJI_20240525124207_0078.jpg')],
    ['DJI_20240525130520_0074.jpg', path.join(PUBLIC_DIR, '..', 'dataset_extracted', 'training_sources', 'OTD', 'test', 'test', 'images', 'DJI_20240525130520_0074.jpg')]
]);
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
    ['/api/v1/parcelles/transport-status', 'GET']
]);
const MAX_API_BYTES = 16 * 1024 * 1024;

function resolveApiMethod(reqPath) {
    if (API_ROUTES.has(reqPath)) return API_ROUTES.get(reqPath);
    if (/^\/api\/v1\/parcelles\/jobs\/[A-Za-z0-9-]+$/.test(reqPath)) return 'GET';
    return null;
}

function problem(res, status, detail) {
    if (res.destroyed || res.writableEnded) return;
    if (res.headersSent) {
        res.destroy();
        return;
    }
    res.writeHead(status, { 'Content-Type': 'application/problem+json' });
    res.end(JSON.stringify({ status, detail, analysisStatus: 'NOT_ANALYZED' }));
}

function proxyApi(req, res, reqPath, gateway, timeoutMs) {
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
    const transport = gateway.protocol === 'https:' ? https : http;
    const upstream = transport.request(new URL(reqPath, gateway), {
        method,
        headers: {
            'Accept': 'application/json',
            'Content-Type': req.headers['content-type'] || 'application/json'
        }
    }, response => {
        if (res.destroyed || res.writableEnded) {
            response.destroy();
            return;
        }
        res.writeHead(response.statusCode, {
            'Content-Type': response.headers['content-type'] || 'application/json'
        });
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
    proxyTimeoutMs = 185000 } = {}) {
    const gateway = new URL(gatewayUrl);
    if (!['http:', 'https:'].includes(gateway.protocol)) {
        throw new Error('OLIVESMART_GATEWAY_URL must use HTTP or HTTPS');
    }
    return http.createServer((req, res) => {
    let reqPath = req.url === '/' ? '/index.html' : req.url.split('?')[0];
    if (reqPath.startsWith('/api/')) {
        proxyApi(req, res, reqPath, gateway, proxyTimeoutMs);
        return;
    }
    const notebookName = path.basename(reqPath);
    const isNotebook = reqPath === `/${notebookName}` && NOTEBOOKS.has(notebookName);
    const isSample = reqPath === `/samples/meknes/${notebookName}` && MEKNES_SAMPLES.has(notebookName);
    const isOtdSample = reqPath === `/samples/otd/${notebookName}` && OTD_SAMPLES.has(notebookName);
    const filePath = isNotebook
        ? path.join(PUBLIC_DIR, '..', 'notebooks', notebookName)
        : isSample ? path.join(MEKNES_SAMPLE_DIR, notebookName)
            : isOtdSample ? OTD_SAMPLES.get(notebookName) : path.join(PUBLIC_DIR, reqPath);
    if (isNotebook) {
        res.setHeader('Content-Disposition', `attachment; filename="${notebookName}"`);
    }
    const ext = path.extname(filePath).toLowerCase();
    const contentType = MIME_TYPES[ext] || 'application/octet-stream';

    fs.stat(filePath, (statErr, stat) => {
        if (statErr || !stat.isFile()) {
            if (statErr && statErr.code === 'ENOENT' && !isNotebook && !isSample && !isOtdSample) {
                // SPA Fallback to index.html
                fs.readFile(path.join(PUBLIC_DIR, 'index.html'), (err2, fallbackContent) => {
                    if (err2) {
                        res.writeHead(404, { 'Content-Type': 'text/plain' });
                        res.end('404 Not Found');
                    } else {
                        res.writeHead(200, {
                            'Content-Type': 'text/html; charset=utf-8',
                            'Cache-Control': 'no-store'
                        });
                        res.end(fallbackContent);
                    }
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
                'Access-Control-Allow-Origin': '*'
            });
            fs.createReadStream(filePath, { start, end }).pipe(res);
            return;
        }

        fs.readFile(filePath, (err, content) => {
            if (err) {
                res.writeHead(500);
                res.end(`Erreur serveur: ${err.code}`);
            } else {
                const headers = {
                    'Content-Type': contentType,
                    'Content-Length': content.length,
                    'Accept-Ranges': 'bytes',
                    'Access-Control-Allow-Origin': '*'
                };
                if (ext === '.html') {
                    headers['Cache-Control'] = 'no-store';
                }
                res.writeHead(200, headers);
                res.end(content);
            }
        });
    });
    });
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
