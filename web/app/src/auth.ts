import {FirebaseError, initializeApp} from "firebase/app";
import {
  type Auth,
  GoogleAuthProvider,
  OAuthProvider,
  type User,
  getAuth,
  isSignInWithEmailLink,
  onAuthStateChanged,
  sendSignInLinkToEmail,
  signInWithEmailLink,
  signInWithPopup,
  signOut as firebaseSignOut,
} from "firebase/auth";
import type {AccountRole, SpeedUnit} from "./api";

const PENDING_EMAIL_KEY = "trainfusion.pendingEmail";
const SESSION_HINT_KEY = "trainfusion.sessionHint";

export interface SessionHint {
  uid: string;
  label: string;
  role: AccountRole;
  speedUnit?: SpeedUnit;
}

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

const apiKey = (import.meta.env.VITE_FIREBASE_API_KEY ?? "").trim();
const projectId = (import.meta.env.VITE_FIREBASE_PROJECT_ID ?? "train-fusion").trim();
const authDomain = (import.meta.env.VITE_FIREBASE_AUTH_DOMAIN ?? `${projectId}.firebaseapp.com`).trim();

export const authConfigured = apiKey.length > 0;

const auth: Auth | null = authConfigured
  ? getAuth(initializeApp({apiKey, authDomain, projectId}))
  : null;

function requireAuth(): Auth {
  if (!auth) {
    throw new Error("Sign-in isn't configured for this build (missing VITE_FIREBASE_API_KEY).");
  }
  return auth;
}

export function subscribeAuth(callback: (user: User | null) => void): () => void {
  if (!auth) {
    callback(null);
    return () => {};
  }
  return onAuthStateChanged(auth, callback);
}

export function providerLabel(user: Pick<User, "providerData">): string {
  const id = user.providerData[0]?.providerId;
  if (id === "apple.com") return "Apple";
  if (id === "google.com") return "Google";
  return "email link";
}

export function userLabel(user: Pick<User, "email" | "providerData">): string {
  return user.email ?? `Signed in with ${providerLabel(user)}`;
}

export async function signInWithApple(): Promise<User | null> {
  const provider = new OAuthProvider("apple.com");
  provider.addScope("email");
  try {
    const result = await signInWithPopup(requireAuth(), provider);
    clearPendingEmail();
    return result.user;
  } catch (err) {
    if (isPopupCancelled(err)) return null;
    throw new Error(describeAuthError(err));
  }
}

export async function signInWithGoogle(): Promise<User | null> {
  const provider = new GoogleAuthProvider();
  provider.addScope("email");
  provider.setCustomParameters({prompt: "select_account"});
  try {
    const result = await signInWithPopup(requireAuth(), provider);
    clearPendingEmail();
    return result.user;
  } catch (err) {
    if (isPopupCancelled(err)) return null;
    throw new Error(describeAuthError(err));
  }
}

export async function sendEmailLink(rawEmail: string): Promise<string> {
  const email = rawEmail.trim();
  if (!email.includes("@")) {
    throw new Error("That doesn't look like an email address.");
  }
  try {
    await sendSignInLinkToEmail(requireAuth(), email, {
      url: `${window.location.origin}/auth/email-link`,
      handleCodeInApp: true,
    });
  } catch (err) {
    throw new Error(describeAuthError(err));
  }
  writePendingEmail(email);
  return email;
}

export function isEmailLinkUrl(href: string): boolean {
  if (!auth) return false;
  return isSignInWithEmailLink(auth, href);
}

export async function completeEmailLink(rawEmail: string, href: string): Promise<User> {
  const email = rawEmail.trim();
  if (!email.includes("@")) {
    throw new Error("That doesn't look like an email address.");
  }
  try {
    const result = await signInWithEmailLink(requireAuth(), email, href);
    clearPendingEmail();
    return result.user;
  } catch (err) {
    throw new Error(describeAuthError(err));
  }
}

export async function signOut(): Promise<void> {
  clearSessionHint();
  clearPendingEmail();
  if (!auth) return;
  await firebaseSignOut(auth);
}

function defaultStorage(): StorageLike | null {
  try {
    return typeof window !== "undefined" ? window.localStorage : null;
  } catch {
    return null;
  }
}

export function readSessionHint(storage: StorageLike | null = defaultStorage()): SessionHint | null {
  if (!storage) return null;
  try {
    const raw = storage.getItem(SESSION_HINT_KEY);
    if (!raw) return null;
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") return null;
    const {uid, label, role, speedUnit} = parsed as Record<string, unknown>;
    if (
      typeof uid !== "string" ||
      uid.length === 0 ||
      typeof label !== "string" ||
      label.length === 0 ||
      (role !== "member" && role !== "admin")
    ) {
      return null;
    }
    const hint: SessionHint = {uid, label, role};
    if (speedUnit === "mph" || speedUnit === "kmh") {
      hint.speedUnit = speedUnit;
    }
    return hint;
  } catch {
    return null;
  }
}

export function writeSessionHint(
  hint: SessionHint,
  storage: StorageLike | null = defaultStorage(),
): void {
  if (!storage) return;
  try {
    storage.setItem(SESSION_HINT_KEY, JSON.stringify(hint));
  } catch {
    // storage may be unavailable (e.g. private browsing restrictions)
  }
}

export function clearSessionHint(storage: StorageLike | null = defaultStorage()): void {
  if (!storage) return;
  try {
    storage.removeItem(SESSION_HINT_KEY);
  } catch {
    // ignore
  }
}

export function readPendingEmail(storage: StorageLike | null = defaultStorage()): string | null {
  if (!storage) return null;
  try {
    return storage.getItem(PENDING_EMAIL_KEY);
  } catch {
    return null;
  }
}

export function writePendingEmail(email: string, storage: StorageLike | null = defaultStorage()): void {
  if (!storage) return;
  try {
    storage.setItem(PENDING_EMAIL_KEY, email);
  } catch {
    // storage may be unavailable (e.g. private browsing restrictions)
  }
}

export function clearPendingEmail(storage: StorageLike | null = defaultStorage()): void {
  if (!storage) return;
  try {
    storage.removeItem(PENDING_EMAIL_KEY);
  } catch {
    // ignore
  }
}

function isPopupCancelled(err: unknown): boolean {
  return (
    err instanceof FirebaseError &&
    (err.code === "auth/popup-closed-by-user" || err.code === "auth/cancelled-popup-request")
  );
}

export function describeAuthError(err: unknown): string {
  if (!(err instanceof FirebaseError)) {
    return err instanceof Error ? err.message : "Sign-in failed.";
  }
  const email =
    typeof err.customData?.email === "string" && err.customData.email.length > 0
      ? err.customData.email
      : null;
  switch (err.code) {
    case "auth/account-exists-with-different-credential":
      return email
        ? `You already have an account with ${email}. Sign in the way you did before.`
        : "You already have an account with this email. Sign in the way you did before.";
    case "auth/invalid-email":
      return "That doesn't look like an email address.";
    case "auth/expired-action-code":
    case "auth/invalid-action-code":
      return "This sign-in link has expired or was already used. Ask for a new one.";
    case "auth/user-disabled":
      return "This account has been disabled.";
    case "auth/popup-blocked":
      return "Your browser blocked the sign-in window. Allow pop-ups for this site and try again.";
    case "auth/network-request-failed":
      return "Couldn't reach the sign-in server. Check your connection and try again.";
    default:
      return `Sign-in failed (${err.code}).`;
  }
}
