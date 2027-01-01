"use strict";

/* About the app, in the settings. pages.version holds its version. */
function setupAbout() {
  const box = $("about");
  $(PYTHON_IN_BROWSER ? "about-server" : "about-browser").hidden = true;
  box.ontoggle = () => {
    $("about-version").textContent = pages.version;
    // It is the last entry, so it opens below the edge of a small screen.
    if (box.open) box.scrollIntoView({ behavior: calm.matches ? "auto" : "smooth", block: "nearest" });
  };
}
