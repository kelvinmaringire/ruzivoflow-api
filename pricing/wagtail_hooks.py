from wagtail_modeladmin.options import ModelAdmin, modeladmin_register

from .models import Plan


class PlanAdmin(ModelAdmin):
    model = Plan
    menu_label = "Plans"
    menu_icon = "group"
    menu_order = 200
    list_display = (
        "name",
        "slug",
        "is_default",
        "max_workflows",
        "ai_assistant_enabled",
        "currency",
        "price_monthly_cents",
        "price_yearly_cents",
    )
    search_fields = ("name", "slug")
    ordering = ("id",)


modeladmin_register(PlanAdmin)
