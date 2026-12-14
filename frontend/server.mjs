import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize } from "node:path";
import { createProxyMiddleware } from "http-proxy-middleware";

const root = process.cwd();

// Environment variables with fallback defaults
const port = Number(process.env.PORT || 5500);
const host = process.env.HOST || "0.0.0.0"; 

// Backend target fallback logic:
// Inside Docker Compose: set BACKEND_URL=http://backend:5501 (or datadesk-backend-app:5501)
// Non-Docker students: automatically falls back to http://127.0.0.1:5501
const backendUrl = process.env.BACKEND_URL || "http://127.0.0.1:5501";

const mimeTypes = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".csv": "text/csv; charset=utf-8",
  ".json": "application/json; charset=utf-8",
};

// -----------------------------------------------------------------------
// CONFIGURE HTTP-PROXY-MIDDLEWARE
// -----------------------------------------------------------------------
const apiProxy = createProxyMiddleware({
  target: backendUrl,
  changeOrigin: true, // Rewrites Host header to match the backend server target
  // Retain custom 502 error behavior if Flask is offline
  onError: (err, req, res) => {
    console.error(`[Proxy Error] Failed to connect to backend at ${backendUrl}:`, err.message);
    res.writeHead(502, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ error: "Backend service unreachable", details: err.message }));
  },
});

createServer((request, response) => {
  const parsedUrl = new URL(request.url, `http://${request.headers.host || "localhost"}`);
  const requestedPath = decodeURIComponent(parsedUrl.pathname);

  // -----------------------------------------------------------------------
  // 1. PROXY API REQUESTS TO FLASK BACKEND
  // -----------------------------------------------------------------------
  if (requestedPath.startsWith("/api/")) {
    // Pass standard Node req & res directly into the proxy middleware
    return apiProxy(request, response);
  }

  // -----------------------------------------------------------------------
  // 2. SERVE STATIC FRONTEND FILES
  // -----------------------------------------------------------------------
  const routePath = requestedPath === "/" ? "index.html" : requestedPath.replace(/^\/+/, "");
  const safePath = normalize(routePath).replace(/^(\.\.[/\\])+/, "");
  const filePath = join(root, safePath);

  if (!filePath.startsWith(root) || !existsSync(filePath) || !statSync(filePath).isFile()) {
    response.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
    response.end("Not found");
    return;
  }

  response.writeHead(200, {
    "Content-Type": mimeTypes[extname(filePath)] || "application/octet-stream",
  });
  createReadStream(filePath).pipe(response);
}).listen(port, host, () => {
  const displayHost = host === "0.0.0.0" ? "127.0.0.1" : host;
  console.log(`==================================================`);
  console.log(`DataDesk frontend running at http://${displayHost}:${port}`);
  console.log(`Proxying /api/* requests to: ${backendUrl}`);
  console.log(`==================================================`);
});
