/** Metadata type registry and JSON deserialisation. */

import type { Metadata, MetadataClass } from "./base.js";
import { GenericMeta } from "./base.js";

const _dec = new TextDecoder();

const REGISTRY = new Map<string, MetadataClass>();

export function registerMetadata(typeName: string, cls: MetadataClass): void {
  REGISTRY.set(typeName, cls);
}

export function metadataFromDict(d: Record<string, unknown>): Metadata {
  const typeName = d.type as string;
  const cls = REGISTRY.get(typeName);
  if (!cls) return GenericMeta.fromDict(d);
  return cls.fromDict(d);
}

export function metaFromJsonBytes(data: Uint8Array): Metadata {
  return metadataFromDict(JSON.parse(_dec.decode(data)));
}

export function registeredTypes(): string[] {
  return [...REGISTRY.keys()].sort();
}
