import { createServer } from 'node:http';

const port = Number(process.env.TUNING_PORT ?? 5174);
let tuning = {};
const clients = new Set();

const server = createServer(async (request, response) => {
  const url = new URL(request.url ?? '/', `http://${request.headers.host ?? '127.0.0.1'}`);

  if (request.method === 'OPTIONS') {
    writeCors(response);
    response.writeHead(204);
    response.end();
    return;
  }

  if ((request.method === 'GET' || request.method === 'HEAD') && url.pathname === '/health') {
    writeJson(response, { ok: true });
    return;
  }

  if ((request.method === 'GET' || request.method === 'HEAD') && url.pathname === '/tuning') {
    writeJson(response, tuning);
    return;
  }

  if (request.method === 'POST' && url.pathname === '/tuning') {
    try {
      const body = await readBody(request);
      tuning = normalize({ ...tuning, ...JSON.parse(body) });
      broadcast(tuning);
      writeJson(response, tuning);
    } catch (error) {
      writeCors(response);
      response.writeHead(400, { 'content-type': 'application/json' });
      response.end(JSON.stringify({ error: error instanceof Error ? error.message : 'Invalid tuning payload.' }));
    }
    return;
  }

  if (request.method === 'GET' && url.pathname === '/events') {
    writeCors(response);
    response.writeHead(200, {
      'content-type': 'text/event-stream',
      'cache-control': 'no-cache',
      connection: 'keep-alive',
    });
    response.write(`event: tuning\ndata: ${JSON.stringify(tuning)}\n\n`);
    clients.add(response);
    request.on('close', () => {
      clients.delete(response);
    });
    return;
  }

  writeCors(response);
  response.writeHead(404, { 'content-type': 'application/json' });
  response.end(JSON.stringify({ error: 'Not found.' }));
});

server.listen(port, '0.0.0.0', () => {
  console.log(`Tuning relay listening on http://0.0.0.0:${port}`);
});

function writeCors(response) {
  response.setHeader('access-control-allow-origin', '*');
  response.setHeader('access-control-allow-methods', 'GET,POST,OPTIONS');
  response.setHeader('access-control-allow-headers', 'content-type');
}

function writeJson(response, value) {
  writeCors(response);
  response.writeHead(200, { 'content-type': 'application/json' });
  response.end(JSON.stringify(value));
}

function broadcast(value) {
  const message = `event: tuning\ndata: ${JSON.stringify(value)}\n\n`;
  for (const client of clients) {
    client.write(message);
  }
}

function readBody(request) {
  return new Promise((resolve, reject) => {
    let body = '';
    request.setEncoding('utf8');
    request.on('data', (chunk) => {
      body += chunk;
      if (body.length > 100_000) {
        reject(new Error('Payload too large.'));
        request.destroy();
      }
    });
    request.on('end', () => resolve(body));
    request.on('error', reject);
  });
}

function normalize(input) {
  const next = {};
  for (const [key, rawValue] of Object.entries(input)) {
    const value = Number(input[key]);
    if (Number.isFinite(value)) {
      next[key] = value;
    } else if (typeof rawValue === 'number') {
      next[key] = rawValue;
    }
  }
  return next;
}
