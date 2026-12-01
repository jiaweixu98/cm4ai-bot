import { isIPv4 } from "node:net";
import { graphBackendUrl } from "../../server/upstreams.mjs";

function isLoopback(hostname) {
  return hostname === 'localhost' || hostname === 'localhost.' || hostname === '[::1]'
    || (isIPv4(hostname) && hostname.startsWith('127.'));
}

// The local chat and Graph run on separate ports. Validate the browser's origin
// here before forwarding account mutations; do not relax Graph's CSRF check.
export async function graphAccountProxy(request, path, {fetchImpl=fetch,
  graphUrl=graphBackendUrl()} = {}) {
  const mutation = !['GET','HEAD'].includes(request.method);
  const target = new URL(path, graphUrl);
  const origin = request.headers.get('origin');
  let forwardedOrigin = origin;
  if (mutation) {
    try {
      const source = new URL(origin);
      if (!['http:','https:'].includes(source.protocol) || source.origin !== origin
        || source.host !== (request.headers.get('host') || new URL(request.url).host)) throw new Error('Origin');
      if (isLoopback(source.hostname) && isLoopback(target.hostname)) forwardedOrigin = target.origin;
    } catch {
      return Response.json({message:'Invalid request origin'}, {status:403});
    }
  }
  const headers = new Headers({Accept:'application/json'});
  const cookie = request.headers.get('cookie');
  if (cookie) headers.set('cookie',cookie);
  if (mutation) {
    headers.set('content-type','application/json');
    headers.set('origin',forwardedOrigin);
  }
  try {
    const response = await fetchImpl(target, {method:request.method,headers,
      ...(mutation ? {body:await request.text()} : {}),cache:'no-store',
      signal:AbortSignal.any([request.signal,AbortSignal.timeout(8000)])});
    return new Response(response.body,{status:response.status,headers:{
      'Content-Type':response.headers.get('content-type') || 'application/json', 'Cache-Control':'no-store'}});
  } catch {
    return Response.json({message:'Saved people are temporarily unavailable'}, {status:502});
  }
}
