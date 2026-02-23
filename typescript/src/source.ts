/**
 * Data-source abstraction for the FBC reader.
 *
 * A {@link DataSource} provides positional reads over a byte stream —
 * local file, HTTP range requests, in-memory buffer, etc.  The
 * {@link Reader} operates exclusively through this interface.
 */

export interface DataSource {
  readAt(offset: number, size: number): Promise<Uint8Array>;
  fileSize(): Promise<number>;
}

/**
 * Pluggable HTTP backend for {@link HttpSource}.
 *
 * Implement this to use a custom HTTP client (e.g. authenticated
 * sessions, retry wrappers, alternative runtimes).
 */
export interface HttpFetcher {
  fetchRange(url: string, offset: number, size: number): Promise<Uint8Array>;
  fetchSize(url: string): Promise<number>;
}

/**
 * Default {@link HttpFetcher} using the global `fetch` API.
 */
export class DefaultHttpFetcher implements HttpFetcher {
  async fetchRange(url: string, offset: number, size: number): Promise<Uint8Array> {
    const resp = await fetch(url, {
      headers: { Range: `bytes=${offset}-${offset + size - 1}` },
    });
    return new Uint8Array(await resp.arrayBuffer());
  }

  async fetchSize(url: string): Promise<number> {
    const resp = await fetch(url, { method: "HEAD" });
    const cl = resp.headers.get("content-length");
    if (!cl) throw new Error("Cannot determine file size (no content-length)");
    return parseInt(cl, 10);
  }
}

/**
 * In-memory DataSource backed by a Uint8Array.
 * Works in both Node.js and browsers.
 */
export class BufferSource implements DataSource {
  constructor(private readonly data: Uint8Array) {}

  async readAt(offset: number, size: number): Promise<Uint8Array> {
    return this.data.subarray(offset, offset + size);
  }

  async fileSize(): Promise<number> {
    return this.data.length;
  }
}

/**
 * HTTP range-request DataSource — works in both Node.js and browsers.
 *
 * Accepts an optional {@link HttpFetcher} to allow custom HTTP
 * implementations.  Falls back to {@link DefaultHttpFetcher} (global `fetch`).
 */
export class HttpSource implements DataSource {
  private _fileSize: number | null = null;
  private readonly fetcher: HttpFetcher;

  constructor(private readonly url: string, fetcher?: HttpFetcher) {
    this.fetcher = fetcher ?? new DefaultHttpFetcher();
  }

  async readAt(offset: number, size: number): Promise<Uint8Array> {
    return this.fetcher.fetchRange(this.url, offset, size);
  }

  async fileSize(): Promise<number> {
    if (this._fileSize !== null) return this._fileSize;
    this._fileSize = await this.fetcher.fetchSize(this.url);
    return this._fileSize;
  }
}
