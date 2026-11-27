import type { NormalizedLandmark } from '@mediapipe/tasks-vision';
import type { ManualFacePins } from './manualFaceLandmarks';
import type { MaskOverlayId } from './maskOverlay2d';
import type { VoicePresetId } from './voiceChanger';

const DB_NAME = 'faceswap_cam_db';
const DB_VERSION = 1;
const STORE_FACES = 'custom_faces';
const STORE_AUDIO = 'custom_audio';
const STORE_PREFS = 'app_prefs';

export interface StoredCustomFace {
  id: string;
  nameEn: string;
  nameBn: string;
  imageBlob: Blob;
  landmarks: NormalizedLandmark[];
  manualPins?: ManualFacePins;
  isManualPinned?: boolean;
  createdAt: number;
}

export interface StoredCustomAudio {
  id: string;
  name: string;
  mimeType: string;
  audioBlob: Blob;
  updatedAt: number;
}

export interface StoredAppPrefs {
  maskOverlayId: MaskOverlayId;
  voicePresetId: VoicePresetId;
  customAudioDubEnabled: boolean;
}

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_FACES)) {
        db.createObjectStore(STORE_FACES, { keyPath: 'id' });
      }
      if (!db.objectStoreNames.contains(STORE_AUDIO)) {
        db.createObjectStore(STORE_AUDIO, { keyPath: 'id' });
      }
      if (!db.objectStoreNames.contains(STORE_PREFS)) {
        db.createObjectStore(STORE_PREFS, { keyPath: 'id' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function saveCustomFaceRecord(record: StoredCustomFace): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_FACES, 'readwrite');
    tx.objectStore(STORE_FACES).put(record);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function loadAllCustomFaces(): Promise<StoredCustomFace[]> {
  try {
    const db = await openDb();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_FACES, 'readonly');
      const req = tx.objectStore(STORE_FACES).getAll();
      req.onsuccess = () => {
        const list = (req.result as StoredCustomFace[]) ?? [];
        list.sort((a, b) => a.createdAt - b.createdAt);
        resolve(list);
      };
      req.onerror = () => reject(req.error);
    });
  } catch {
    return [];
  }
}

export async function deleteCustomFaceRecord(id: string): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_FACES, 'readwrite');
    tx.objectStore(STORE_FACES).delete(id);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function saveCustomAudioRecord(audio: StoredCustomAudio): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_AUDIO, 'readwrite');
    tx.objectStore(STORE_AUDIO).put(audio);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function loadCustomAudioRecord(): Promise<StoredCustomAudio | null> {
  try {
    const db = await openDb();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_AUDIO, 'readonly');
      const req = tx.objectStore(STORE_AUDIO).get('active_custom_audio');
      req.onsuccess = () => resolve((req.result as StoredCustomAudio | undefined) ?? null);
      req.onerror = () => reject(req.error);
    });
  } catch {
    return null;
  }
}

export async function saveAppPrefs(prefs: StoredAppPrefs): Promise<void> {
  try {
    const db = await openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_PREFS, 'readwrite');
      tx.objectStore(STORE_PREFS).put({ id: 'prefs', ...prefs });
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch {
    // Ignore storage errors silently
  }
}

export async function loadAppPrefs(): Promise<StoredAppPrefs | null> {
  try {
    const db = await openDb();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_PREFS, 'readonly');
      const req = tx.objectStore(STORE_PREFS).get('prefs');
      req.onsuccess = () => {
        const res = req.result as (StoredAppPrefs & { id: string }) | undefined;
        resolve(res ?? null);
      };
      req.onerror = () => reject(req.error);
    });
  } catch {
    return null;
  }
}
