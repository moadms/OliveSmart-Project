const http = require('http');
const fs = require('fs');
const path = require('path');

const PORT = 3000;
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

const server = http.createServer((req, res) => {
    let reqPath = req.url === '/' ? '/index.html' : req.url.split('?')[0];
    if (reqPath === '/presentation_prof.html') reqPath = '/Preparation_Reunion_Encadrant_Pr_Lachgar.html';
    if (reqPath === '/guide_explication.html') reqPath = '/Synthese_Pedagogique_Fonctionnement_OliveSmart.html';
    let filePath = path.join(PUBLIC_DIR, reqPath);
    const ext = path.extname(filePath).toLowerCase();
    const contentType = MIME_TYPES[ext] || 'application/octet-stream';

    fs.stat(filePath, (statErr, stat) => {
        if (statErr || !stat.isFile()) {
            if (statErr && statErr.code === 'ENOENT') {
                // SPA Fallback to index.html
                fs.readFile(path.join(PUBLIC_DIR, 'index.html'), (err2, fallbackContent) => {
                    if (err2) {
                        res.writeHead(404, { 'Content-Type': 'text/plain' });
                        res.end('404 Not Found');
                    } else {
                        res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
                        res.end(fallbackContent);
                    }
                });
            } else {
                res.writeHead(500);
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
                res.writeHead(200, {
                    'Content-Type': contentType,
                    'Content-Length': content.length,
                    'Accept-Ranges': 'bytes',
                    'Access-Control-Allow-Origin': '*'
                });
                res.end(content);
            }
        });
    });
});

server.listen(PORT, () => {
    console.log(`==================================================================`);
    console.log(`🚀 Frontend React OliveSmart démarré sur : http://localhost:${PORT}`);
    console.log(`🔗 Connecté au Microservice Spring Boot : http://localhost:8080`);
    console.log(`==================================================================`);
});
