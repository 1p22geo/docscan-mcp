from docling.backend.image_backend import ImageDocumentBackend
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    RapidOcrOptions,
    ThreadedPdfPipelineOptions,
)
from docling.datamodel.accelerator_options import AcceleratorOptions, AcceleratorDevice
from docling.document_converter import DocumentConverter, FormatOption
from docling.pipeline.threaded_standard_pdf_pipeline import ThreadedStandardPdfPipeline


from docling.pipeline.simple_pipeline import SimplePipeline

def get_converter():
    # Use AcceleratorOptions to try and use GPU (CUDA or MPS) if available
    acc_options = AcceleratorOptions(device=AcceleratorDevice.AUTO)
    
    # Standard PDF pipeline but with everything disabled for speed
    po_pdf = ThreadedPdfPipelineOptions()
    po_pdf.do_ocr = False 
    po_pdf.do_table_structure = False # Critical for speed
    po_pdf.accelerator_options = acc_options
    
    # Image pipeline
    po_img = ThreadedPdfPipelineOptions()
    po_img.do_ocr = True 
    po_img.ocr_options = RapidOcrOptions()
    po_img.accelerator_options = acc_options
    
    return DocumentConverter(
        format_options={
            InputFormat.PDF: FormatOption(
                pipeline_cls=ThreadedStandardPdfPipeline, 
                pipeline_options=po_pdf,
                backend=PyPdfiumDocumentBackend,
            ),
            InputFormat.IMAGE: FormatOption(
                pipeline_options=po_img,
                pipeline_cls=ThreadedStandardPdfPipeline,
                backend=ImageDocumentBackend,
            ),
        }
    )

