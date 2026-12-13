"use strict";
// Whole Earth Search without a server: the query model, the vector scan and the text lookups all run
// in the visitor's browser. Data files are the output of pipeline/export_static.py, fetched from
// window.WES_DATA (config.js). Same result shapes as the old /api endpoints.
const WES = (() => {
  const DATA = window.WES_DATA;
  const MODEL = "Xenova/bge-small-en-v1.5"; // ONNX build of the model embed.py indexes with
  const PREFIX = "Represent this sentence for searching relevant passages: "; // = embed.QUERY_PREFIX
  const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
  // A commit-pinned data URL never changes, so keep downloads forever; a moving one (…/main/, local) is refetched.
  const IMMUTABLE = /\/resolve\/[0-9a-f]{40}\//.test(DATA);
  const url = (f) => `${DATA}/${f}`;
  const once = (fn) => { let p; return () => (p ??= fn().catch((e) => { p = undefined; throw e; })); };

  async function get(f, init) {
    const r = await fetch(url(f), init);
    if (!r.ok) throw new Error(`${f}: ${r.status} ${r.statusText}`);
    return r;
  }

  // Whole file as an ArrayBuffer, kept in the Cache API (the hub redirects to signed URLs the HTTP cache can't reuse).
  async function file(f, onBytes) {
    const cache = IMMUTABLE ? await caches.open("wes").catch(() => null) : null;
    const hit = await cache?.match(url(f));
    if (hit) return hit.arrayBuffer();
    const r = await get(f), parts = [];
    let size = 0;
    for (const reader = r.body.getReader(); ;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      size += value.length;
      onBytes?.(size);
    }
    const buf = new Uint8Array(size);
    let o = 0;
    for (const p of parts) { buf.set(p, o); o += p.length; }
    if (cache) {
      try { // out of quota / private mode: still works, just downloads again next visit
        await cache.put(url(f), new Response(buf));
        for (const k of await cache.keys()) if (!k.url.startsWith(DATA + "/")) cache.delete(k); // older data versions
      } catch {}
    }
    return buf.buffer;
  }

  // The hub answers every request with a redirect to a signed CDN URL (valid about an hour). Going through
  // it for each of the ~25 slices a search needs took 4-5 s; resolving it once per file takes that to well under 1 s.
  // cache: "no-store" matters: Chrome's HTTP cache locks per URL, which runs same-file Range requests one at a time.
  const direct = {};
  async function ranged(name, range, retry = true) {
    const hit = direct[name];
    const r = await fetch(hit || url(name), { headers: { Range: range }, cache: "no-store" }).catch((e) => { if (!hit) throw e; });
    if (r?.status === 206) { direct[name] ??= r.url; return r; }
    if (hit && retry) { delete direct[name]; return ranged(name, range, false); } // signed URL expired
    throw new Error(r.ok ? `${name}: server ignored the Range request` : `${name}: ${r.status} ${r.statusText}`);
  }

  // Records `idxs` of a blob written by export_static.blob(), via HTTP Range. Neighbours share a request.
  async function records(name, off, idxs) {
    const want = [...new Set(idxs)].sort((a, b) => a - b), out = new Map(), groups = [];
    for (const i of want) {
      const g = groups.at(-1);
      if (g && off[i] - off[g.at(-1) + 1] < 16384) g.push(i); else groups.push([i]);
    }
    const dec = new TextDecoder();
    await Promise.all(groups.map(async (g) => {
      const a = off[g[0]], b = off[g.at(-1) + 1];
      if (a === b) { for (const i of g) out.set(i, ""); return; }
      const r = await ranged(name, `bytes=${a}-${b - 1}`);
      const buf = new Uint8Array(await r.arrayBuffer());
      for (const i of g) out.set(i, dec.decode(buf.subarray(off[i] - a, off[i + 1] - a)));
    }));
    return out;
  }

  const meta = once(async () => {
    const m = JSON.parse(new TextDecoder().decode(await file("meta.json")));
    m.page_pub = Uint16Array.from(m.page_pub);
    m.pub_pages = new Uint32Array(m.publications.length);
    for (const p of m.page_pub) m.pub_pages[p]++;
    m.page_of = new Map(m.page_leaf.map((leaf, i) => [`${m.publications[m.page_pub[i]].identifier}/${leaf}`, i]));
    return m;
  });
  const u32 = async (f) => new Uint32Array(await file(f));
  const pagesOff = once(() => u32("pages.txt.off"));

  // The one-time big download: vectors + query model. `progress` is 0..1 over both.
  const got = { emb: 0, model: 0 }, EMB_MB = 44, MODEL_MB = 34;
  let listener = null;
  const report = () => listener?.((got.emb * EMB_MB + got.model * MODEL_MB) / (EMB_MB + MODEL_MB));
  const index = once(async () => {
    const m = await meta();
    const [emb, chunkPage, snipOff, embed] = await Promise.all([
      file("emb.i8", (b) => { got.emb = b / (m.n * m.dim); report(); }).then((b) => new Int8Array(b)),
      u32("chunk_page.u32"), u32("snip.txt.off"),
      import(TRANSFORMERS).then(({ pipeline }) => pipeline("feature-extraction", MODEL, {
        dtype: "q8", // 34 MB; top-10 results overlap 9-10/10 with the full model
        progress_callback: (p) => { if (p.status === "progress" && p.file?.endsWith(".onnx") && p.total) { got.model = p.loaded / p.total; report(); } },
      })),
    ]);
    if (emb.length !== m.n * m.dim) throw new Error("search index download is incomplete");
    got.emb = got.model = 1;
    return { m, emb, chunkPage, snipOff, embed };
  });

  const image = (id, leaf) => `https://archive.org/download/${id}/page/leaf${leaf}_w700.jpg`;

  async function catalog() {
    const m = await meta();
    return { collections: m.collections, publications: m.publications };
  }

  // onProgress(fraction) fires only while the first-visit download is running.
  async function search({ q, cols = [], pubs = [], k = 30 }, onProgress) {
    listener = onProgress;
    let ix;
    try { ix = await index(); } finally { listener = null; }
    const { m, emb, chunkPage, snipOff, embed } = ix, D = m.dim;
    // Filter semantics as before: each non-empty list must match (AND); applied before ranking.
    const ok = m.publications.map((p) => (!pubs.length || pubs.includes(p.identifier)) && (!cols.length || cols.includes(p.collection)));
    const qv = (await embed(PREFIX + q, { pooling: "cls", normalize: true })).data;
    // ponytail: brute-force scan on the main thread (~60 ms for 115k x 384); move to a Worker / WASM SIMD if the index grows 10x
    const sims = new Float32Array(m.n), rows = new Uint32Array(m.n);
    let n = 0;
    for (let r = 0; r < m.n; r++) {
      if (!ok[m.page_pub[chunkPage[r]]]) continue;
      let d = 0;
      for (let j = 0, o = r * D; j < D; j++) d += emb[o + j] * qv[j];
      sims[r] = d;
      rows[n++] = r;
    }
    const order = rows.subarray(0, n).sort((a, b) => sims[b] - sims[a]);
    // Best k pages, each with up to 5 matching chunks drawn from the top k*40 chunks.
    const pages = new Map();
    for (let i = 0; i < order.length && (i < k * 40 || pages.size < k); i++) {
      const r = order[i], hits = pages.get(chunkPage[r]);
      if (hits) { if (hits.length < 5) hits.push(r); } else if (pages.size < k) pages.set(chunkPage[r], [r]);
    }
    const text = await records("snip.txt", snipOff, [...pages.values()].flat());
    return {
      results: [...pages].map(([p, rs]) => {
        const pub = m.publications[m.page_pub[p]];
        return {
          page_id: p, identifier: pub.identifier, publication: pub.title, collection: pub.collection,
          leaf: m.page_leaf[p], page_label: m.page_label[p], image: image(pub.identifier, m.page_leaf[p]),
          matches: rs.map((r) => ({
            kind: m.extra[r]?.[0] || "text", title: m.extra[r]?.[1] || null, text: text.get(r),
            distance: Math.round((1 - sims[r] / m.scale) * 1000) / 1000,
          })),
        };
      }),
    };
  }

  async function page(id, leaf) {
    const [m, off] = await Promise.all([meta(), pagesOff()]);
    const i = m.page_of.get(`${id}/${leaf}`);
    if (i == null) throw new Error("Not Found");
    const rec = JSON.parse((await records("pages.txt", off, [i])).get(i));
    const pub = m.publications[m.page_pub[i]], label = m.page_label[i];
    const near = (j) => (j >= 0 && j < m.page_pub.length && m.page_pub[j] === m.page_pub[i] ? j : null);
    const prev = near(i - 1), next = near(i + 1);
    return {
      page_id: i, identifier: id, publication: pub.title, collection: pub.collection, leaf, page_label: label,
      image: image(id, leaf), text: rec.text, summary: rec.summary || null, topics: rec.topics || [], tags: rec.tags || [],
      prev_leaf: prev == null ? null : m.page_leaf[prev], prev_label: prev == null ? null : m.page_label[prev],
      next_leaf: next == null ? null : m.page_leaf[next], next_label: next == null ? null : m.page_label[next],
      pages: m.pub_pages[m.page_pub[i]],
      // reader's n{N} skips non-displayed leaves, so prefer the printed label; n{leaf} is approximate
      archive_url: `https://archive.org/details/${id}/page/${label ? encodeURIComponent(label) : "n" + leaf}/mode/1up`,
    };
  }

  return { catalog, search, page, warm: () => index().catch(() => {}) };
})();
