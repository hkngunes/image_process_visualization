"use strict";

/* The user's own images, listed next to the demo images. Only references are
   kept where possible: with the server the path (webgui/user_images.py), in the
   browser a file handle. An entry is {key, name, kind, path}:

   kind "path":    a file of this computer, at path
        "handle":  a file the browser may read again after asking
        "copy":    a copy in this browser, where handles do not exist
        "restored": a copy in the app's folder, from a backup

   The functions below are used by backup.js as well. */

/* All entries, the newest first. */
async function listUserImages() {
  return [];
}

/* The file as a File. Throws an Error with a text for the user if it was moved
   or is not permitted. May ask for permission, so call it after a press. */
async function readUserImage(key) {
  throw new Error(key);
}

/* Takes it off the list. Never deletes the user's file. */
async function removeUserImage(key) {}

/* Replaces the list by that of a backup: [{key, name, kind, path, file}], file
   being a Blob. Where the original can still be reached it is used,
   otherwise the given file is kept. Returns the names that could not be restored. */
async function restoreUserImages(images) {
  return [];
}

function setupUserImages() {}
