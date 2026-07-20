from os.path import basename, splitext
from rest_framework.serializers import Field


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
                "heroFlatButtonTitle": block.get("heroFlatButtonTitle"),
                "heroFlatButtonHref": block.get("heroFlatButtonHref"),
            }

            image = block.get("heroImage")
            if image:
                filename, _extension = splitext(image.file.name)
                item_data["heroImage"] = {
                    "image": request.build_absolute_uri(image.file.url) if request else image.file.url,
                    "name": basename(filename),
                }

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


class AudiencesField(Field):
    def to_representation(self, value):
        data = []

        for item in value:
            block = item.value
            data.append({
                "icon": block.get("icon"),
                "title": block.get("title"),
                "description": block.get("description"),
            })

        return data


class CapabilitiesField(Field):
    def to_representation(self, value):
        data = []

        for item in value:
            block = item.value
            data.append({
                "icon": block.get("icon"),
                "title": block.get("title"),
                "description": block.get("description"),
            })

        return data


class HowItWorksField(Field):
    def to_representation(self, value):
        data = []

        for item in value:
            block = item.value
            data.append({
                "icon": block.get("icon"),
                "title": block.get("title"),
                "description": block.get("description"),
            })

        return data


class PopularNodesField(Field):
    def to_representation(self, value):
        data = []

        for item in value:
            block = item.value
            data.append({
                "icon": block.get("icon"),
                "title": block.get("title"),
                "category": block.get("category"),
            })

        return data


class ShowcaseField(Field):
    def to_representation(self, value):
        for item in value:
            block = item.value
            return {
                "eyebrow": block.get("eyebrow") or "",
                "title": block.get("title"),
                "description": block.get("description"),
                "bullets": list(block.get("bullets") or []),
            }

        return None


class CtaField(Field):
    def to_representation(self, value):
        for item in value:
            block = item.value
            return {
                "eyebrow": block.get("eyebrow") or "",
                "title": block.get("title"),
                "description": block.get("description"),
                "primaryLabel": block.get("primaryLabel"),
                "primaryHref": block.get("primaryHref"),
                "secondaryLabel": block.get("secondaryLabel") or "",
                "secondaryHref": block.get("secondaryHref") or "",
            }

        return None
