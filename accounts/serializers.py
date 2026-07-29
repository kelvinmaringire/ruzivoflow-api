from django.contrib.auth.models import User

from rest_framework import serializers

from .models import ExtendedUser


class ChangePasswordSerializer(serializers.Serializer):
    old_password = serializers.CharField(required=True, write_only=True)
    new_password = serializers.CharField(required=True, write_only=True, min_length=8)


class PasswordResetRequestSerializer(serializers.Serializer):
    email = serializers.EmailField(required=True)


class PasswordResetConfirmSerializer(serializers.Serializer):
    uid = serializers.CharField(required=True)
    token = serializers.CharField(required=True)
    new_password = serializers.CharField(required=True, write_only=True, min_length=8)


class UserSerializer(serializers.ModelSerializer):
    class Meta:
        model = User
        fields = '__all__'
        extra_kwargs = {'password': {'write_only': True}}
        # Privilege fields are never client-settable — registration and self-service
        # profile edits are the only writers of this serializer, and neither should
        # be able to grant themselves staff/superuser access or edit auth metadata.
        read_only_fields = [
            'is_staff', 'is_superuser', 'is_active',
            'groups', 'user_permissions', 'date_joined', 'last_login',
        ]

    def create(self, validated_data):
        password = validated_data.pop('password', None)
        user = User.objects.create(**validated_data)
        if password:
            user.set_password(password)
            user.save()
        return user

    def update(self, instance, validated_data):
        password = validated_data.pop('password', None)
        for attr, value in validated_data.items():
            setattr(instance, attr, value)
        if password:
            instance.set_password(password)
        instance.save()
        return instance


class ExtendedUserSerializer(serializers.ModelSerializer):
    image_url = serializers.SerializerMethodField('get_image_url')
    plan_detail = serializers.SerializerMethodField('get_plan_detail')

    class Meta:
        model = ExtendedUser
        fields = '__all__'
        # `user` must always be the authenticated caller (server-set in the view), and
        # `plan` is only ever meant to change via the payment/entitlements flow —
        # never a directly client-writable field on the generic profile form.
        read_only_fields = ['user', 'plan']

    def get_image_url(self, obj):
        if obj.pic:
            request = self.context.get('request')
            image_url = obj.pic.file.url
            return request.build_absolute_uri(image_url)
        return None

    def get_plan_detail(self, obj):
        from pricing.entitlements import get_default_plan
        from pricing.serializers import PlanSummarySerializer

        plan = obj.plan or get_default_plan()
        if plan is None:
            return None
        return PlanSummarySerializer(plan).data

