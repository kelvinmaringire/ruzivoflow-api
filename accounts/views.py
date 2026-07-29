from urllib.parse import urlencode

from django.contrib.auth.models import User
from django.contrib.auth.tokens import PasswordResetTokenGenerator
from django.core.mail import send_mail
from django.conf import settings
from django.http import HttpResponseRedirect
from django.utils.encoding import force_bytes, force_str
from django.utils.http import urlsafe_base64_decode, urlsafe_base64_encode

from rest_framework import generics, permissions, status
from rest_framework.response import Response
from rest_framework.views import APIView
from rest_framework_simplejwt.tokens import RefreshToken

from .models import ExtendedUser
from .serializers import (
    UserSerializer,
    ExtendedUserSerializer,
    ChangePasswordSerializer,
    PasswordResetRequestSerializer,
    PasswordResetConfirmSerializer,
)


class UserListCreate(generics.ListCreateAPIView):
    """POST (registration) stays open to anyone; GET (list) is how the SPA looks up
    its own profile by id, so it's authenticated and scoped to the caller only —
    never the full user table."""

    queryset = User.objects.all()
    serializer_class = UserSerializer

    def get_permissions(self):
        if self.request.method == 'POST':
            return [permissions.AllowAny()]
        return [permissions.IsAuthenticated()]

    def get_queryset(self):
        user = self.request.user
        if not getattr(user, 'is_authenticated', False):
            return User.objects.none()
        return User.objects.filter(pk=user.id)


class UserUpdate(generics.RetrieveUpdateAPIView):
    queryset = User.objects.all()
    serializer_class = UserSerializer
    permission_classes = [permissions.IsAuthenticated]

    def get_queryset(self):
        return User.objects.filter(pk=self.request.user.id)


class ExtendedUserListCreate(generics.ListCreateAPIView):
    queryset = ExtendedUser.objects.all()
    serializer_class = ExtendedUserSerializer
    permission_classes = [permissions.IsAuthenticated]

    def get_queryset(self):
        return ExtendedUser.objects.filter(user=self.request.user)

    def perform_create(self, serializer):
        serializer.save(user=self.request.user)


class ExtendedUserUpdate(generics.RetrieveUpdateAPIView):
    queryset = ExtendedUser.objects.all()
    serializer_class = ExtendedUserSerializer
    permission_classes = [permissions.IsAuthenticated]

    def get_queryset(self):
        return ExtendedUser.objects.filter(user=self.request.user)


class ChangePasswordView(APIView):
    permission_classes = [permissions.IsAuthenticated]

    def post(self, request):
        serializer = ChangePasswordSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        user: User = request.user
        if not user.check_password(serializer.validated_data["old_password"]):
            return Response({"detail": "Old password is incorrect."}, status=status.HTTP_400_BAD_REQUEST)

        user.set_password(serializer.validated_data["new_password"])
        user.save(update_fields=["password"])
        return Response({"detail": "Password updated successfully."})


class PasswordResetRequestView(APIView):
    permission_classes = [permissions.AllowAny]

    def post(self, request):
        serializer = PasswordResetRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        email = serializer.validated_data["email"]
        user = User.objects.filter(email__iexact=email).first()

        # Always return success to avoid account enumeration.
        if not user:
            return Response({"detail": "If an account exists for this email, a reset email has been sent."})

        token_generator = PasswordResetTokenGenerator()
        uid = urlsafe_base64_encode(force_bytes(user.pk))
        token = token_generator.make_token(user)

        from_email = getattr(settings, "DEFAULT_FROM_EMAIL", None) or "no-reply@ruzivoflow.com"
        subject = "Password reset"
        message = (
            "You requested a password reset.\n\n"
            f"uid: {uid}\n"
            f"token: {token}\n\n"
            "Use these values in the password reset confirm API to set a new password.\n"
            "If you did not request this, you can ignore this email."
        )

        try:
            send_mail(subject, message, from_email, [email], fail_silently=False)
        except Exception:
            # Don't leak email delivery issues to clients; frontend can re-try.
            pass

        return Response({"detail": "If an account exists for this email, a reset email has been sent."})


class PasswordResetConfirmView(APIView):
    permission_classes = [permissions.AllowAny]

    def post(self, request):
        serializer = PasswordResetConfirmSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        uid = serializer.validated_data["uid"]
        token = serializer.validated_data["token"]
        new_password = serializer.validated_data["new_password"]

        try:
            user_id = force_str(urlsafe_base64_decode(uid))
            user = User.objects.get(pk=user_id)
        except Exception:
            return Response({"detail": "Invalid reset token."}, status=status.HTTP_400_BAD_REQUEST)

        token_generator = PasswordResetTokenGenerator()
        if not token_generator.check_token(user, token):
            return Response({"detail": "Invalid reset token."}, status=status.HTTP_400_BAD_REQUEST)

        user.set_password(new_password)
        user.save(update_fields=["password"])
        return Response({"detail": "Password reset successfully."})


def social_jwt_redirect(request):
    """
    Landing point for django-allauth after a Google login/signup completes
    (see FRONTEND_URL / SOCIALACCOUNT_PROVIDERS in settings). Allauth logs
    the user into a Django session; the SPA only understands JWTs, so this
    mints a token pair and hands it to the frontend via a URL fragment
    (never sent to any server, unlike a query string) for the SPA to pick
    up exactly like a normal username/password login.
    """
    frontend_url = settings.FRONTEND_URL.rstrip("/")

    if not request.user.is_authenticated:
        return HttpResponseRedirect(f"{frontend_url}/auth/login?error=google_auth_failed")

    refresh = RefreshToken.for_user(request.user)
    fragment = urlencode({"access": str(refresh.access_token), "refresh": str(refresh)})
    return HttpResponseRedirect(f"{frontend_url}/auth/social/callback#{fragment}")
