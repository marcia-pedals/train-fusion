import {describe, expect, it} from "vitest";
import {
  type StorageLike,
  clearPendingEmail,
  clearSessionHint,
  readPendingEmail,
  readSessionHint,
  userLabel,
  writePendingEmail,
  writeSessionHint,
} from "./auth";

function makeMemoryStorage(): StorageLike {
  const map = new Map<string, string>();
  return {
    getItem: (key) => map.get(key) ?? null,
    setItem: (key, value) => {
      map.set(key, value);
    },
    removeItem: (key) => {
      map.delete(key);
    },
  };
}

function makeThrowingStorage(): StorageLike {
  return {
    getItem: () => {
      throw new Error("storage blocked");
    },
    setItem: () => {
      throw new Error("storage blocked");
    },
    removeItem: () => {
      throw new Error("storage blocked");
    },
  };
}

describe("sessionHint storage", () => {
  it("round-trips member and admin hints and clears cleanly", () => {
    const storage = makeMemoryStorage();
    expect(readSessionHint(storage)).toBeNull();

    writeSessionHint({uid: "u1", label: "you@example.com", role: "member"}, storage);
    expect(readSessionHint(storage)).toEqual({
      uid: "u1",
      label: "you@example.com",
      role: "member",
    });

    writeSessionHint({uid: "u1", label: "you@example.com", role: "admin", speedUnit: "kmh"}, storage);
    expect(readSessionHint(storage)).toEqual({
      uid: "u1",
      label: "you@example.com",
      role: "admin",
      speedUnit: "kmh",
    });

    clearSessionHint(storage);
    expect(readSessionHint(storage)).toBeNull();
  });

  it("ignores malformed or invalid stored values", () => {
    const cases = [
      "not json",
      "null",
      "[]",
      JSON.stringify({uid: "", label: "a@b.com", role: "member"}),
      JSON.stringify({uid: "u1", label: "", role: "member"}),
      JSON.stringify({uid: "u1", label: "a@b.com", role: "superuser"}),
      JSON.stringify({label: "a@b.com", role: "member"}),
    ];

    for (const raw of cases) {
      const storage = makeMemoryStorage();
      storage.setItem("trainfusion.sessionHint", raw);
      expect(readSessionHint(storage)).toBeNull();
    }
  });

  it("handles missing or throwing storage without throwing", () => {
    expect(readSessionHint(null)).toBeNull();
    expect(() => writeSessionHint({uid: "u1", label: "a@b.com", role: "member"}, null)).not.toThrow();
    expect(() => clearSessionHint(null)).not.toThrow();

    const throwing = makeThrowingStorage();
    expect(readSessionHint(throwing)).toBeNull();
    expect(() => writeSessionHint({uid: "u1", label: "a@b.com", role: "member"}, throwing)).not.toThrow();
    expect(() => clearSessionHint(throwing)).not.toThrow();
  });
});

describe("userLabel", () => {
  it("prefers email and falls back to provider label", () => {
    expect(userLabel({email: "rider@example.com", providerData: []})).toBe("rider@example.com");
    expect(
      userLabel({email: null, providerData: [{providerId: "apple.com"} as never]}),
    ).toBe("Signed in with Apple");
    expect(
      userLabel({email: null, providerData: [{providerId: "google.com"} as never]}),
    ).toBe("Signed in with Google");
    expect(userLabel({email: null, providerData: []})).toBe("Signed in with email link");
  });
});

describe("pendingEmail storage", () => {
  it("round-trips and clears pending email cleanly", () => {
    const storage = makeMemoryStorage();
    expect(readPendingEmail(storage)).toBeNull();
    writePendingEmail("rider@example.com", storage);
    expect(readPendingEmail(storage)).toBe("rider@example.com");
    clearPendingEmail(storage);
    expect(readPendingEmail(storage)).toBeNull();
  });

  it("handles missing or throwing storage without throwing", () => {
    expect(readPendingEmail(null)).toBeNull();
    expect(() => writePendingEmail("rider@example.com", null)).not.toThrow();
    expect(() => clearPendingEmail(null)).not.toThrow();

    const throwing = makeThrowingStorage();
    expect(readPendingEmail(throwing)).toBeNull();
    expect(() => writePendingEmail("rider@example.com", throwing)).not.toThrow();
    expect(() => clearPendingEmail(throwing)).not.toThrow();
  });
});
