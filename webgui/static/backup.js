"use strict";

/* Backups of the personal data: one zip file each, with manifest.json and the
   user's images. */

/* All that the app keeps in localStorage. Only these are saved and restored. */
const PERSONAL_KEYS = [
  /^image-algorithms\/(language|pseudocode-language|theme|lesson-level)$/,
  /^image-algorithms\/saved\/\w+$/,
  /^image-algorithms\/notes\/\w+\/(intro|advanced|professional)(\/draft)?$/,
];

function setupBackup() {}
