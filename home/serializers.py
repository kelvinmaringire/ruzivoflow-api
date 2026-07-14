from os.path import basename, splitext
from rest_framework.serializers import Field


class ImageSerializedField(Field):
    def to_representation(self, value):
        request = self.context.get("request")
        filename, _extension = splitext(value.file.name)
        return {
            "image": request.build_absolute_uri(value.file.url) if request else value.file.url,
            "name": basename(filename),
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
