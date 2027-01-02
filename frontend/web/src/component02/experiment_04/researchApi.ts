import { ApiError } from "../../api/client";

const path = "/api/component02/experiment-04";

// Only public research operations can use the loopback API. Case writes always
// use the authenticated, same-origin client and must never be replayed here.
export async function researchRequest<T>(operation: "form" | "assess", body?: unknown): Promise<T> {
  const local = location.protocol === "http:" &&
    ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname) &&
    location.port !== "" && location.port !== "8000";
  const relative = path + "/" + operation;
  const urls = local ? ["http://127.0.0.1:8000" + relative, relative] : [relative];
  for (const url of urls) {
    try {
      const response = await fetch(url, {
        method: operation === "form" ? "GET" : "POST",
        cache: "no-store",
        credentials: "omit",
        headers: {Accept: "application/json", ...(body ? {"Content-Type": "application/json"} : {})},
        body: body ? JSON.stringify(body) : undefined,
      });
      if (!response.ok) throw new ApiError("Experiment 04 request failed", response.status);
      const type = response.headers.get("content-type")?.split(";")[0].trim() || "unknown content type";
      if (type !== "application/json") {
        throw new SyntaxError(`${url} returned HTTP ${response.status} ${type} instead of JSON`);
      }
      return await response.json() as T;
    } catch (error) {
      if (url === relative || !(error instanceof TypeError || error instanceof SyntaxError)) throw error;
    }
  }
  throw new Error("Research API unavailable");
}
