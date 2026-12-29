// The viewer's dev server. What it shows names recordings, which are private (AGENTS.md), so
// it is never built for or deployed anywhere, and served only on 127.0.0.1 or, by
// `just psf-view`, on the machine's tailnet address (the owner's own devices).
//
//   /data/<path>         data/phone-sensor-fusion/<path>: what the pipeline wrote
//   /runs.json           the finished evaluation runs (eval/runs/<run>/meta.json), newest first
//   /audio/<id>/<file>   a recording's own audio (recordings/raw/<id>/<file> in the shared data
//                        directory, ~/data/train-fusion: common/paths.py; .m4a only),
//                        which model/ride_view.py names; nothing else of the raw recording
//
// Both with HTTP range requests, which seeking in audio needs; with an ETag, so a page
// opened again gets 304s instead of the files again; and gzipped where that helps (over the
// tailnet a ride's files take seconds). Open pages reload when a run finishes.
import {createReadStream, readdirSync, readFileSync, statSync} from "node:fs";
import type {IncomingMessage, ServerResponse} from "node:http";
import os from "node:os";
import path from "node:path";
import {fileURLToPath} from "node:url";
import {constants as zlib, createGzip} from "node:zlib";
import react from "@vitejs/plugin-react";
import {defineConfig, type Plugin} from "vite";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DATA = path.resolve(HERE, "../../data/phone-sensor-fusion");
const SHARED = process.env.TRAIN_FUSION_SHARED || path.join(os.homedir(), "data", "train-fusion");
const RAW = path.join(SHARED, "recordings", "raw");
const TYPES: Record<string, string> = {
  ".parquet": "application/vnd.apache.parquet", ".json": "application/json", ".bin": "application/octet-stream",
  ".m4a": "audio/mp4", ".png": "image/png",
};
const RUNS = path.join(DATA, "eval", "runs");
// What gzip shrinks (Parquet, audio and images are compressed already). Level 1: on a 7 MB
// spectrogram it gives up 3% to level 6 but is 3x faster, faster than any link it goes over.
const GZIP = new Set([".json", ".bin"]);

/** Every finished run's meta.json (a run writes it last), newest first. */
function listRuns(): {name: string; written: string}[] {
  let names: string[];
  try {
    names = readdirSync(RUNS);
  } catch {
    return [];
  }
  const out = [];
  for (const name of names) {
    try {
      out.push({...JSON.parse(readFileSync(path.join(RUNS, name, "meta.json"), "utf8")), name});
    } catch {
      // unfinished, or not a run
    }
  }
  return out.sort((a, b) => Date.parse(b.written) - Date.parse(a.written));
}

/** Serve files under `root`, those `allow` accepts, with range requests, ETags and gzip. */
function serveFiles(root: string, allow: (file: string) => boolean = () => true) {
  return (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const rel = decodeURIComponent((req.url ?? "/").split("?")[0]);
    const file = path.resolve(root, "." + rel);
    if (!file.startsWith(root + path.sep) || !allow(file)) return next();
    let size: number, etag: string;
    try {
      const st = statSync(file);
      if (!st.isFile()) return next();
      size = st.size;
      etag = `W/"${size.toString(36)}-${Math.floor(st.mtimeMs).toString(36)}"`;
    } catch {
      res.statusCode = 404;
      return res.end(`not found: ${rel} (has the pipeline run?)`);
    }
    // no-cache: the browser keeps the file but asks each time whether it changed (the ETag)
    res.setHeader("Cache-Control", "no-cache");
    res.setHeader("ETag", etag);
    res.setHeader("Vary", "Accept-Encoding");
    if (req.headers["if-none-match"]?.split(/\s*,\s*/).includes(etag)) {
      res.statusCode = 304;
      return res.end();
    }
    res.setHeader("Content-Type", TYPES[path.extname(file)] ?? "application/octet-stream");
    res.setHeader("Accept-Ranges", "bytes");
    const m = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range ?? "");
    const ifRange = req.headers["if-range"];  // a range of the version it has, else the whole file
    if (m && (m[1] || m[2]) && (!ifRange || ifRange === etag)) {
      const start = m[1] ? Number(m[1]) : Math.max(size - Number(m[2]), 0);
      const end = m[1] && m[2] ? Math.min(Number(m[2]), size - 1) : size - 1;
      if (start > end) {
        res.statusCode = 416;
        res.setHeader("Content-Range", `bytes */${size}`);
        return res.end();
      }
      res.statusCode = 206;
      res.setHeader("Content-Range", `bytes ${start}-${end}/${size}`);
      res.setHeader("Content-Length", end - start + 1);
      createReadStream(file, {start, end}).on("error", () => res.end()).pipe(res);
    } else if (GZIP.has(path.extname(file)) && /\bgzip\b/.test(String(req.headers["accept-encoding"] ?? ""))) {
      res.setHeader("Content-Encoding", "gzip");
      createReadStream(file).on("error", () => res.end())
        .pipe(createGzip({level: zlib.Z_BEST_SPEED})).on("error", () => res.end()).pipe(res);
    } else {
      res.setHeader("Content-Length", size);
      createReadStream(file).on("error", () => res.end()).pipe(res);
    }
  };
}

function data(): Plugin {
  return {
    name: "psf-data",
    configureServer(server) {
      // a run finished (its meta.json, written last) or was deleted: reload the page
      server.watcher.add(RUNS);
      let pending: NodeJS.Timeout | undefined;
      server.watcher.on("all", (event, file) => {
        const rel = path.relative(RUNS, file).split(path.sep);
        const done = rel.length === 2 && (rel[1] === "meta.json" || rel[1] === "comfort.json");
        const gone = rel.length === 1 && rel[0] !== ".." && event === "unlinkDir";
        if (!done && !gone) return;
        clearTimeout(pending);
        pending = setTimeout(() => server.ws.send({type: "full-reload"}), 500);
      });
      server.middlewares.use("/runs.json", (_req, res) => {
        res.setHeader("Content-Type", "application/json");
        res.setHeader("Cache-Control", "no-cache");
        res.end(JSON.stringify(listRuns()));
      });
      server.middlewares.use("/data", serveFiles(DATA));
      server.middlewares.use("/audio", serveFiles(RAW, (f) => path.extname(f) === ".m4a"));
    },
  };
}

export default defineConfig({
  plugins: [react(), data()],
  // allowedHosts: the tailnet's MagicDNS names (<machine>.<tailnet>.ts.net), which Vite
  // otherwise turns away; names on the tailnet are Tailscale's to give out.
  server: {host: "127.0.0.1", port: 3040, strictPort: true, allowedHosts: [".ts.net"]},
});
