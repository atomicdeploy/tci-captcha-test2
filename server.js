'use strict';

const http = require('http');
const https = require('https');
const fs = require('fs');
const path = require('path');

const PORT = process.env.PORT || 3000;
const DATA_DIR = path.join(__dirname, 'data');
const PUBLIC_DIR = path.join(__dirname, 'public');

if (!fs.existsSync(DATA_DIR)) {
    fs.mkdirSync(DATA_DIR, { recursive: true });
}

const MIME = {
    '.html': 'text/html; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.js': 'application/javascript; charset=utf-8',
    '.json': 'application/json; charset=utf-8',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.gif': 'image/gif',
};

function cors(res) {
    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, DELETE, OPTIONS');
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
}

function json(res, statusCode, data) {
    cors(res);
    res.writeHead(statusCode, { 'Content-Type': 'application/json; charset=utf-8' });
    res.end(JSON.stringify(data));
}

function readBody(req) {
    return new Promise((resolve, reject) => {
        const chunks = [];
        req.on('data', c => chunks.push(c));
        req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
        req.on('error', reject);
    });
}

function serveStatic(filePath, res) {
    const ext = path.extname(filePath).toLowerCase();
    const ct = MIME[ext] || 'application/octet-stream';
    fs.readFile(filePath, (err, data) => {
        if (err) {
            cors(res);
            res.writeHead(404, { 'Content-Type': 'text/plain' });
            res.end('Not Found');
            return;
        }
        cors(res);
        res.writeHead(200, { 'Content-Type': ct });
        res.end(data);
    });
}

function proxyCaptcha(res) {
    const options = {
        hostname: 'internet.tci.ir',
        path: '/panel/captcha/',
        method: 'GET',
        headers: {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'image/webp,image/apng,image/*,*/*;q=0.8',
            'Cache-Control': 'no-cache',
        },
        timeout: 10000,
    };

    const req = https.request(options, proxyRes => {
        const ct = proxyRes.headers['content-type'] || 'image/png';
        cors(res);
        res.writeHead(200, {
            'Content-Type': ct,
            'Cache-Control': 'no-store',
        });
        proxyRes.pipe(res);
    });

    req.on('timeout', () => {
        req.destroy(new Error('Request timed out'));
    });

    req.on('error', err => {
        json(res, 502, { error: 'Captcha proxy error: ' + err.message });
    });

    req.end();
}

function getSampleFilePath(font, digit) {
    return path.join(DATA_DIR, `font${font}_digit${digit}.json`);
}

function handleSaveSample(req, res) {
    readBody(req).then(body => {
        const { font, digit, pixels, width, height } = JSON.parse(body);

        if (font === undefined || digit === undefined || !pixels || !width || !height) {
            return json(res, 400, { error: 'Missing required fields' });
        }

        const file = getSampleFilePath(font, digit);
        let samples = [];
        if (fs.existsSync(file)) {
            try { samples = JSON.parse(fs.readFileSync(file, 'utf8')); } catch (_) { samples = []; }
        }
        samples.push({ pixels, width, height, ts: Date.now() });
        fs.writeFileSync(file, JSON.stringify(samples));
        json(res, 200, { saved: true, total: samples.length });
    }).catch(err => json(res, 400, { error: err.message }));
}

function handleGetSamples(res) {
    const result = {};
    try {
        const files = fs.readdirSync(DATA_DIR).filter(f => f.endsWith('.json'));
        for (const file of files) {
            const m = file.match(/^font(\d+)_digit(\d+)\.json$/);
            if (m) {
                const key = `${m[1]}_${m[2]}`;
                try { result[key] = JSON.parse(fs.readFileSync(path.join(DATA_DIR, file), 'utf8')); } catch (_) {}
            }
        }
    } catch (_) {}
    json(res, 200, result);
}

function handleDeleteSamples(res) {
    try {
        const files = fs.readdirSync(DATA_DIR).filter(f => f.endsWith('.json'));
        for (const file of files) fs.unlinkSync(path.join(DATA_DIR, file));
        json(res, 200, { deleted: files.length });
    } catch (err) {
        json(res, 500, { error: err.message });
    }
}

const server = http.createServer((req, res) => {
    const u = new URL(req.url, 'http://localhost');
    const pathname = u.pathname;

    if (req.method === 'OPTIONS') {
        cors(res);
        res.writeHead(204);
        res.end();
        return;
    }

    if (pathname === '/api/captcha' && req.method === 'GET') {
        proxyCaptcha(res);
        return;
    }

    if (pathname === '/api/samples') {
        if (req.method === 'GET') { handleGetSamples(res); return; }
        if (req.method === 'POST') { handleSaveSample(req, res); return; }
        if (req.method === 'DELETE') { handleDeleteSamples(res); return; }
    }

    // Static files
    let filePath;
    if (pathname === '/' || pathname === '') {
        filePath = path.join(PUBLIC_DIR, 'index.html');
    } else {
        // Prevent directory traversal: resolve the full path and ensure it stays inside PUBLIC_DIR
        filePath = path.resolve(PUBLIC_DIR, pathname.replace(/^\/+/, ''));
        if (!filePath.startsWith(PUBLIC_DIR + path.sep) && filePath !== PUBLIC_DIR) {
            cors(res);
            res.writeHead(403, { 'Content-Type': 'text/plain' });
            res.end('Forbidden');
            return;
        }
    }

    serveStatic(filePath, res);
});

server.listen(PORT, () => {
    console.log(`TCI Captcha Labeler → http://localhost:${PORT}`);
    console.log('Press Ctrl+C to stop.');
});
