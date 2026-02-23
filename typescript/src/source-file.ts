/**
 * File-based DataSource — **Node.js only** (uses `node:fs`).
 */

import * as fs from "node:fs";
import type { DataSource } from "./source.js";

export class FileSource implements DataSource {
  private fd: number;
  private ownsFd: boolean;

  constructor(pathOrFd: string | number) {
    if (typeof pathOrFd === "string") {
      this.fd = fs.openSync(pathOrFd, "r");
      this.ownsFd = true;
    } else {
      this.fd = pathOrFd;
      this.ownsFd = false;
    }
  }

  async readAt(offset: number, size: number): Promise<Uint8Array> {
    const buf = new Uint8Array(size);
    fs.readSync(this.fd, buf, 0, size, offset);
    return buf;
  }

  async fileSize(): Promise<number> {
    return fs.fstatSync(this.fd).size;
  }

  close(): void {
    if (this.ownsFd) {
      fs.closeSync(this.fd);
    }
  }
}
