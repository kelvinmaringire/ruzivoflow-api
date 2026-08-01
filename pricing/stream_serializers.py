from rest_framework.serializers import Field


def _price_value(block, key):
    price = block.get("price") or {}
    if not isinstance(price, dict):
        return None
    value = price.get(key)
    return value if value is not None and value != "" else None


def _price_label_value(block, key):
    labels = block.get("priceLabel") or {}
    if not isinstance(labels, dict):
        return None
    value = labels.get(key)
    return value or None


def _cta_to_representation(cta):
    if not cta:
        return None
    data = {
        "label": cta.get("label"),
        "kind": cta.get("kind") or "outline",
    }
    to_name = cta.get("to_name")
    if to_name:
        data["to"] = {"name": to_name}
    action = cta.get("action")
    if action:
        data["action"] = action
    message = cta.get("message")
    if message:
        data["message"] = message
    return data


class PlanCardsField(Field):
    def to_representation(self, value):
        data = []
        for item in value or []:
            block = item.value
            features = []
            for feature in block.get("features") or []:
                if isinstance(feature, dict):
                    features.append({
                        "text": feature.get("text"),
                        "included": bool(feature.get("included")),
                        "icon": feature.get("icon") or "",
                    })
            data.append({
                "id": block.get("id"),
                "name": block.get("name"),
                "icon": block.get("icon") or "",
                "badge": block.get("badge") or None,
                "highlighted": bool(block.get("highlighted")),
                "description": block.get("description"),
                "price": {
                    "monthly": _price_value(block, "monthly"),
                    "yearly": _price_value(block, "yearly"),
                },
                "priceLabel": {
                    "monthly": _price_label_value(block, "monthly"),
                    "yearly": _price_label_value(block, "yearly"),
                },
                "cta": _cta_to_representation(block.get("cta")),
                "features": features,
            })
        return data


class HeroImageField(Field):
    def to_representation(self, image):
        if not image:
            return None
        request = self.context.get("request")
        url = image.file.url
        return {
            "image": request.build_absolute_uri(url) if request else url,
            "name": image.title,
        }


class FaqsField(Field):
    def to_representation(self, value):
        data = []
        for item in value or []:
            block = item.value
            data.append({
                "id": block.get("id"),
                "question": block.get("question"),
                "answer": block.get("answer"),
                "icon": block.get("icon") or "",
            })
        return data


class CtaButtonsField(Field):
    def to_representation(self, value):
        return [
            {
                "label": item.value.get("label"),
                "icon": item.value.get("icon") or "",
                "href": item.value.get("href"),
                "kind": item.value.get("kind") or "primary",
                "audience": item.value.get("audience") or "all",
            }
            for item in value or []
        ]
