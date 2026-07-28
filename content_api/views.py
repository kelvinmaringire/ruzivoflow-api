from django.db.models import Q
from wagtail.documents.models import Document
from wagtail.images.models import Image
from wagtail.models import Collection
from rest_framework import generics, status
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response

from content_api.serializers import DocumentSerializer, ImageSerializer, CollectionSerializer

# Shared "Ruzivoflow Data" collection — same carve-out node_editor.ai_assistant.assistant
# uses so every user can read/attach sample datasets alongside their own uploads.
from node_editor.ai_assistant.assistant import RUZIVOFLOW_DATA_COLLECTION_ID


def _own_or_shared(user):
    return Q(uploaded_by_user=user) | Q(collection_id=RUZIVOFLOW_DATA_COLLECTION_ID)


class DocumentListCreate(generics.ListCreateAPIView):
    queryset = Document.objects.all()
    serializer_class = DocumentSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        return Document.objects.filter(_own_or_shared(self.request.user))

    def create(self, request, *args, **kwargs):
        files = request.FILES.getlist('file')
        if not files:
            return Response(
                {'detail': 'No file provided.'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        collection = request.data.get('collection')

        if len(files) == 1:
            data = {'file': files[0]}
            if collection is not None:
                data['collection'] = collection
            serializer = self.get_serializer(data=data)
            serializer.is_valid(raise_exception=True)
            serializer.save()
            return Response(serializer.data, status=status.HTTP_201_CREATED)

        documents = []
        errors = []
        for file in files:
            data = {'file': file}
            if collection is not None:
                data['collection'] = collection
            serializer = self.get_serializer(data=data)
            if not serializer.is_valid():
                errors.append({'file': file.name, 'errors': serializer.errors})
                continue
            documents.append(serializer.save())

        if not documents:
            return Response(
                {'detail': 'All uploads failed.', 'errors': errors},
                status=status.HTTP_400_BAD_REQUEST,
            )

        output = self.get_serializer(documents, many=True).data
        if errors:
            return Response(
                {'created': output, 'errors': errors},
                status=status.HTTP_201_CREATED,
            )
        return Response(output, status=status.HTTP_201_CREATED)

class DocumentRetrieveUpdateDestroy(generics.RetrieveUpdateDestroyAPIView):
    queryset = Document.objects.all()
    serializer_class = DocumentSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        return Document.objects.filter(_own_or_shared(self.request.user))

# Images
class ImageListCreate(generics.ListCreateAPIView):
    queryset = Image.objects.all()
    serializer_class = ImageSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        return Image.objects.filter(_own_or_shared(self.request.user))

    def perform_create(self, serializer):
        serializer.save(uploaded_by_user=self.request.user)

class ImageRetrieveUpdateDestroy(generics.RetrieveUpdateDestroyAPIView):
    queryset = Image.objects.all()
    serializer_class = ImageSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        return Image.objects.filter(_own_or_shared(self.request.user))

# Collections — a shared taxonomy tree (no per-user owner field), so just require
# login rather than trying to scope individual collections to a user.
class CollectionListCreate(generics.ListCreateAPIView):
    queryset = Collection.objects.all()
    serializer_class = CollectionSerializer
    permission_classes = [IsAuthenticated]

class CollectionRetrieveUpdateDestroy(generics.RetrieveUpdateDestroyAPIView):
    queryset = Collection.objects.all()
    serializer_class = CollectionSerializer
    permission_classes = [IsAuthenticated]
