from rest_framework.serializers import Field


class PageImageField(Field):
    """Wagtail Image FK -> the {image, name} shape the frontend's getImageUrl reads."""

    def to_representation(self, image):
        if not image:
            return None
        request = self.context.get("request")
        url = image.file.url
        return {
            "image": request.build_absolute_uri(url) if request else url,
            "name": image.title,
        }


class ServiceCardsField(Field):
    def to_representation(self, value):
        data = []
        for item in value or []:
            block = item.value
            data.append({
                # The StreamField child's own UUID. ServiceCardBlock declares no id
                # field of its own — nothing matches these cards up with anything
                # server-side, so this exists purely as a stable v-for key.
                "id": str(item.id),
                "icon": block.get("icon") or "",
                "title": block.get("title") or "",
                "description": block.get("description") or "",
                "bulletsTitle": block.get("bulletsTitle") or "",
                "bullets": [str(bullet) for bullet in (block.get("bullets") or []) if bullet],
            })
        return data


class HostingFeaturesField(Field):
    def to_representation(self, value):
        return [
            {
                "icon": item.value.get("icon") or "",
                "text": item.value.get("text") or "",
            }
            for item in value or []
        ]


class HostingCtaButtonsField(Field):
    def to_representation(self, value):
        return [
            {
                "label": item.value.get("label") or "",
                "icon": item.value.get("icon") or "",
                "action": item.value.get("action") or "link",
                "href": item.value.get("href") or "",
                "message": item.value.get("message") or "",
                "kind": item.value.get("kind") or "primary",
                "audience": item.value.get("audience") or "all",
            }
            for item in value or []
        ]
