from django.db import migrations


def seed_prices_and_settings(apps, schema_editor):
    Plan = apps.get_model("pricing", "Plan")
    PaymentSettings = apps.get_model("pricing", "PaymentSettings")

    Plan.objects.filter(slug="starter").update(
        currency="ZAR", price_monthly_cents=0, price_yearly_cents=0
    )
    # Matches the existing frontend fallback copy (pricing-store.js): R300/mo,
    # or R200/mo-equivalent when billed yearly (R200 * 12 = R2400/yr).
    Plan.objects.filter(slug="pro").update(
        currency="ZAR", price_monthly_cents=30000, price_yearly_cents=240000
    )

    PaymentSettings.objects.get_or_create(
        defaults={
            "paystack_enabled": True,
            "bank_transfer_enabled": True,
            "cash_enabled": False,
            "bank_name": "Bank Zero",
            "bank_branch_code": "435000",
            "bank_account_number": "70052879388",
            "bank_account_reference_note": "Use your account email or username as the payment reference.",
            "cash_instructions": "Contact support to arrange a cash payment.",
        }
    )


def noop_reverse(apps, schema_editor):
    pass


class Migration(migrations.Migration):

    dependencies = [
        ("pricing", "0006_paymentsettings_plan_currency_and_more"),
    ]

    operations = [
        migrations.RunPython(seed_prices_and_settings, noop_reverse),
    ]
