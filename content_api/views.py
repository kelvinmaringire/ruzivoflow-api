from wagtail.documents.models import Document
from wagtail.images.models import Image
from wagtail.models import Collection
from rest_framework import generics, status
from rest_framework.response import Response

from content_api.serializers import DocumentSerializer, ImageSerializer, CollectionSerializer


class DocumentListCreate(generics.ListCreateAPIView):
    queryset = Document.objects.all()
    serializer_class = DocumentSerializer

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

# Images
class ImageListCreate(generics.ListCreateAPIView):
    queryset = Image.objects.all()
    serializer_class = ImageSerializer

class ImageRetrieveUpdateDestroy(generics.RetrieveUpdateDestroyAPIView):
    queryset = Image.objects.all()
    serializer_class = ImageSerializer

# Collections
class CollectionListCreate(generics.ListCreateAPIView):
    queryset = Collection.objects.all()
    serializer_class = CollectionSerializer

class CollectionRetrieveUpdateDestroy(generics.RetrieveUpdateDestroyAPIView):
    queryset = Collection.objects.all()
    serializer_class = CollectionSerializer
