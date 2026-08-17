"""
The letterhead: the Ruzivoflow mark and the contact block that sit at the top
of every generated report.

Contact details come from ``mail.signature.footer_contact()`` — the same
Wagtail FooterSettings record that renders the site footer on ruzivoflow.com
and the signature on outgoing mail. Reading it rather than restating it here
is the whole point: an editor who changes the phone number in the admin
changes it on the website, in email, and in every report generated afterwards,
instead of leaving three copies to drift apart.

The logo is a file shipped inside this package rather than a Wagtail image or
a path into ruzivoflow-web. The web assets are not mounted into the API
container, and a report that renders without its letterhead because a database
row is missing is worse than one that carries a mark checked into the source
tree next to the code that draws it.

Nothing here raises. A report is worth shipping without a logo; it is not
worth failing over one.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from node_editor.utils.mail.signature import FooterContact, footer_contact

logger = logging.getLogger(__name__)

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_FILE = ASSETS_DIR / "ruzivoflow-logo.png"

#: Intrinsic size of the shipped mark, used to preserve its aspect ratio
#: without opening the file. Both renderers scale to a target width.
LOGO_WIDTH_PX = 802
LOGO_HEIGHT_PX = 166
LOGO_ASPECT = LOGO_HEIGHT_PX / LOGO_WIDTH_PX


def logo_path() -> Optional[Path]:
    """The mark, or None when it is missing from the install."""
    try:
        if LOGO_FILE.is_file():
            return LOGO_FILE
    except OSError:  # pragma: no cover — unreadable mount
        pass
    logger.warning("Report letterhead logo not found at %s", LOGO_FILE)
    return None


def logo_height_for(width: float) -> float:
    """The height that keeps the mark's aspect ratio at ``width``."""
    return width * LOGO_ASPECT


def contact() -> FooterContact:
    """The same contact record the site footer and mail signature use."""
    return footer_contact()


def contact_lines(details: Optional[FooterContact] = None) -> List[str]:
    """
    The contact block, ordered as it reads on the website footer.

    Returned as plain strings because the two renderers style them very
    differently — right-aligned small caps in the PDF, a table cell in Word —
    and the only thing they need to agree on is which details appear and in
    what order.
    """
    c = details or contact()
    lines = [value for value in (c.email, c.phone, c.address) if value]
    if c.website:
        # Shown without the scheme: it is a letterhead, not a link, and
        # "https://" earns none of the width it costs.
        lines.append(c.website.replace("https://", "").replace("http://", "").rstrip("/"))
    return lines
