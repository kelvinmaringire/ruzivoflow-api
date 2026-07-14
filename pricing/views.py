from rest_framework import generics
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from .entitlements import me_payload
from .models import Plan
from .serializers import PlanSerializer


class PlanListView(generics.ListAPIView):
    """GET /pricing/plans/ — assignable app plans + entitlements."""

    queryset = Plan.objects.all()
    serializer_class = PlanSerializer
    permission_classes = [AllowAny]


class PricingMeView(APIView):
    """GET /pricing/me/ — current user's plan gates for the editor."""

    permission_classes = [IsAuthenticated]

    def get(self, request):
        return Response(me_payload(request.user))
