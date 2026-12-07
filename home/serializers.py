from os.path import basename, splitext
from rest_framework.serializers import Field

from wagtail.images.blocks import ImageChooserBlock


class ImageSerializedField(Field):
    def to_representation(self, value):
        request = self.context.get('request')
        filename, extension = splitext(value.file.name)
        filename_without_extension = basename(filename)
        return {
            "image": request.build_absolute_uri(value.file.url),
            "name": filename_without_extension
        }

class PortfolioItemBlockField(Field):
    def to_representation(self, value):
        request = self.context.get('request')
        data = []

        for item in value:
            item_data = {
                'name': item.value['name'],
                'client': item.value['client'],
                'platform': item.value['platform'],
                'description': str(item.value['description']),
                'technologies': [tech['name'] for tech in item.value['technologies']],
                'website_url': item.value.get('website_url'),
                'play_store_url': item.value.get('play_store_url'),
                'app_store_url': item.value.get('app_store_url'),
                'year': item.value['year'],
            }

            # Handle client_logo
            if item.value['client_logo']:
                filename, extension = splitext(item.value['client_logo'].file.name)
                item_data['client_logo'] = {
                    "image": request.build_absolute_uri(item.value['client_logo'].file.url),
                    "name": basename(filename)
                }

            # Handle image
            if item.value['image']:
                filename, extension = splitext(item.value['image'].file.name)
                item_data['image'] = {
                    "image": request.build_absolute_uri(item.value['image'].file.url),
                    "name": basename(filename)
                }

            data.append(item_data)

        return data


class SocialMediaItemBlockField(Field):
    def to_representation(self, value):
        request = self.context.get('request')
        data = []

        for item in value:
            item_data = {
                'name': item.value['name'],
                'link': item.value.get('link'),
            }

            # Handle image
            if item.value['image']:
                filename, extension = splitext(item.value['image'].file.name)
                item_data['image'] = {
                    "image": request.build_absolute_uri(item.value['image'].file.url),
                    "name": basename(filename)
                }

            data.append(item_data)

        return data


<<<<<<< Updated upstream
   
=======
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
>>>>>>> Stashed changes
