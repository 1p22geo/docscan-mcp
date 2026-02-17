from docling.backend.image_backend import ImageDocumentBackend
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    RapidOcrOptions,
    ThreadedPdfPipelineOptions,
)
from docling.document_converter import DocumentConverter, FormatOption
from docling.pipeline.threaded_standard_pdf_pipeline import ThreadedStandardPdfPipeline


def get_converter():
    po = ThreadedPdfPipelineOptions()
    po.do_ocr = True
    po.allow_external_plugins = True
    po.ocr_options = RapidOcrOptions()
    po.ocr_batch_size = 4

    return DocumentConverter(
        format_options={
            InputFormat.PDF: FormatOption(
                pipeline_options=po,
                pipeline_cls=ThreadedStandardPdfPipeline,
                backend=PyPdfiumDocumentBackend,
            ),
            InputFormat.IMAGE: FormatOption(
                pipeline_options=po,
                pipeline_cls=ThreadedStandardPdfPipeline,
                backend=ImageDocumentBackend,
            ),
        }
    )
