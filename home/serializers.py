from os.path import basename, splitext
from rest_framework import serializers
from rest_framework.serializers import Field


def image_payload(image, request):
    """Shape a Wagtail image the way the frontend expects, or None when unset."""
    if not image:
        return None

    filename, _extension = splitext(image.file.name)
    return {
        "image": request.build_absolute_uri(image.file.url) if request else image.file.url,
        "name": basename(filename),
    }


def _human_size(num_bytes):
    """1234567 -> '1.2 MB'. Sizes here are installer-scale, so MB/GB is enough."""
    if not num_bytes:
        return ""

    size = float(num_bytes)
    for unit in ("bytes", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            if unit == "bytes":
                return f"{int(size)} bytes"
            return f"{size:.1f} {unit}"
        size /= 1024

    return ""


def document_payload(document, request):
    """Shape a Wagtail document as a download link, or None when unset.

    `document.url` points at Wagtail's serve view, which answers with
    `Content-Disposition: attachment` — so the browser downloads the installer
    instead of trying to display it.
    """
    if not document:
        return None

    try:
        size = document.file.size
    except (OSError, ValueError):
        # File missing from storage — still return the link rather than 500.
        size = 0

    return {
        "url": request.build_absolute_uri(document.url) if request else document.url,
        "filename": document.filename,
        "size": size,
        "sizeLabel": _human_size(size),
    }


class HeroBlockField(Field):
    def to_representation(self, value):
        request = self.context.get("request")
        data = []

        for item in value:
            block = item.value
            item_data = {
                "heroTitle": block.get("heroTitle"),
                "heroTagline": block.get("heroTagline"),
                "heroSubtitle": str(block.get("heroSubtitle") or ""),
                "heroOutlineButtonTitle": block.get("heroOutlineButtonTitle"),
                "heroOutlineButtonHref": block.get("heroOutlineButtonHref"),
                "heroOutlineButtonAuthenticatedHref": block.get("heroOutlineButtonAuthenticatedHref"),
                "heroOutlineButtonIcon": block.get("heroOutlineButtonIcon") or "",
                "heroFlatButtonTitle": block.get("heroFlatButtonTitle"),
                "heroFlatButtonHref": block.get("heroFlatButtonHref"),
                "heroFlatButtonIcon": block.get("heroFlatButtonIcon") or "",
                "heroDesktopButtonTitle": block.get("heroDesktopButtonTitle") or "",
                "heroDesktopButtonTarget": block.get("heroDesktopButtonTarget") or "",
            }

            image = image_payload(block.get("heroImage"), request)
            if image:
                item_data["heroImage"] = image

            data.append(item_data)

        return data


class LegalBlockField(Field):
    def to_representation(self, value):
        data = []

        for item in value:
            block = item.value
            data.append({
                "privacy_policy": str(block.get("privacy_policy") or ""),
                "terms_of_service": str(block.get("terms_of_service") or ""),
            })

        return data


class SectionField(Field):
    """Serializes a landing-page section: its heading, artwork, and repeated items.

    Subclasses list the item keys they carry; every section is capped at one
    block, so the field represents the first one or None. `extra_keys` carries
    the plain-text fields a single section adds on top of the shared heading.
    """

    item_keys = ()
    extra_keys = ()

    def to_representation(self, value):
        request = self.context.get("request")

        for item in value:
            block = item.value
            return {
                "eyebrow": block.get("eyebrow") or "",
                "title": block.get("title") or "",
                "subtitle": block.get("subtitle") or "",
                "image": image_payload(block.get("image"), request),
                **{key: block.get(key) or "" for key in self.extra_keys},
                "items": [
                    {key: entry.get(key) for key in self.item_keys}
                    for entry in (block.get("items") or [])
                ],
            }

        return None


class PainPointsField(SectionField):
    item_keys = ("icon", "title", "description")
    extra_keys = ("note",)


class AudiencesField(SectionField):
    item_keys = ("icon", "title", "description")


class CapabilitiesField(SectionField):
    item_keys = ("icon", "title", "description")


class HowItWorksField(SectionField):
    item_keys = ("icon", "title", "description")


class PopularNodesField(SectionField):
    item_keys = ("icon", "title", "category")


class AiField(SectionField):
    item_keys = ("icon", "title", "description", "linkLabel", "linkHref")


class DownloadField(Field):
    """Serializes the desktop-download section.

    `downloadUrl` collapses the document and the fallback URL into the single
    value the button needs, so the frontend never has to know which one an
    editor used.
    """

    def to_representation(self, value):
        request = self.context.get("request")

        for item in value:
            block = item.value
            installer = document_payload(block.get("installer"), request)
            released_on = block.get("releasedOn")

            return {
                "eyebrow": block.get("eyebrow") or "",
                "title": block.get("title") or "",
                "subtitle": block.get("subtitle") or "",
                "image": image_payload(block.get("image"), request),
                "installer": installer,
                "downloadUrl": (installer or {}).get("url") or block.get("fallbackUrl") or "",
                "version": block.get("version") or "",
                "releasedOn": released_on.isoformat() if released_on else "",
                "buttonLabel": block.get("buttonLabel") or "",
                "buttonIcon": block.get("buttonIcon") or "",
                "docsLabel": block.get("docsLabel") or "",
                "docsHref": block.get("docsHref") or "",
                "requirements": list(block.get("requirements") or []),
                "note": block.get("note") or "",
                "items": [
                    {key: entry.get(key) for key in ("icon", "title", "description")}
                    for entry in (block.get("items") or [])
                ],
            }

        return None


class ShowcaseField(Field):
    def to_representation(self, value):
        request = self.context.get("request")

        for item in value:
            block = item.value
            return {
                "eyebrow": block.get("eyebrow") or "",
                "title": block.get("title"),
                "description": block.get("description"),
                "image": image_payload(block.get("image"), request),
                "imageAlt": block.get("imageAlt") or "",
                "bullets": list(block.get("bullets") or []),
                "bulletIcon": block.get("bulletIcon") or "",
                "badgeLabel": block.get("badgeLabel") or "",
            }

        return None


def _stream_items(stream, keys, request=None, image_keys=()):
    """Flatten a StreamField of StructBlocks into a list of plain dicts."""
    items = []

    for item in stream or []:
        block = item.value
        entry = {key: block.get(key) for key in keys}
        for key in image_keys:
            entry[key] = image_payload(block.get(key), request)
        items.append(entry)

    return items


def footer_payload(footer, request=None):
    """Shape FooterSettings the way the site footer consumes it."""
    return {
        "brand": footer.brand,
        "tagline": footer.tagline,
        "copyrightLine": footer.copyright_line,
        "headings": {
            "site": footer.site_links_heading,
            "contact": footer.contact_heading,
            "ecosystem": footer.ecosystem_heading,
        },
        "contact": {
            "email": footer.contact_email,
            "phone": footer.contact_phone,
            "phoneHref": footer.contact_phone_href,
            "address": footer.contact_address,
            "mapsUrl": footer.contact_maps_url,
            "chatLabel": footer.contact_chat_label,
            "chatUrl": footer.contact_chat_url,
        },
        "siteLinks": _stream_items(footer.site_links, ("label", "href")),
        "socialLinks": _stream_items(footer.social_links, ("name", "url", "icon")),
        "ecosystemApps": _stream_items(
            footer.ecosystem_apps,
            (
                "name",
                "platformLabel",
                "tagline",
                "description",
                "websiteUrl",
                "websiteLabel",
                "playStoreUrl",
                "playStoreLabel",
            ),
            request=request,
            image_keys=("logo",),
        ),
    }


class FooterResponseSerializer(serializers.Serializer):
    """Documents the /api/home/footer/ response shape for the OpenAPI schema."""

    brand = serializers.CharField()
    tagline = serializers.CharField()
    copyrightLine = serializers.CharField()
    headings = serializers.DictField(child=serializers.CharField())
    contact = serializers.DictField(child=serializers.CharField())
    siteLinks = serializers.ListField(child=serializers.DictField())
    socialLinks = serializers.ListField(child=serializers.DictField())
    ecosystemApps = serializers.ListField(child=serializers.DictField())
