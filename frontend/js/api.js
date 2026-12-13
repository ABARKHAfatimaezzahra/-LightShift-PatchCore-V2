const BASE = '/api';
async function request(path, options = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), options.timeout ?? 45000);
  try {
    const response = await fetch(`${BASE}${path}`, { ...options, signal: controller.signal });
    if (!response.ok) {
      let detail = `${response.status} ${response.statusText}`;
      try { const body = await response.json(); detail = body.detail || detail; } catch {}
      throw new Error(detail);
    }
    return response;
  } catch (error) {
    if (error.name === 'AbortError') throw new Error('The request timed out. The inference service may still be processing.');
    throw error;
  } finally { clearTimeout(timer); }
}
const query = params => { const s = new URLSearchParams(); Object.entries(params || {}).forEach(([k,v]) => { if (v !== '' && v !== null && v !== undefined && v !== 'All') s.set(k, v); }); return s.size ? `?${s}` : ''; };
export const api = {
  get: async (path, params, timeout) => (await request(`${path}${query(params)}`, { timeout })).json(),
  postForm: async (path, form, timeout = 600000) => (await request(path, { method: 'POST', body: form, timeout })).json(),
  patch: async (path, body) => (await request(path, { method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })).json(),
  blob: async (path, params) => (await request(`${path}${query(params)}`, { timeout: 60000 })).blob(),
  text: async (path, params) => (await request(`${path}${query(params)}`, { timeout: 60000 })).text(),
};
export function formData(fields) { const fd = new FormData(); Object.entries(fields).forEach(([k,v]) => { if (v !== undefined && v !== null) fd.append(k, v); }); return fd; }
