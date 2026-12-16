from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field


class SupportedDocumentType(str, Enum):
    PURCHASE_ORDER = "PURCHASE_ORDER"
    COMMERCIAL_INVOICE = "COMMERCIAL_INVOICE"
    PACKING_LIST = "PACKING_LIST"
    PROFORMA_INVOICE = "PROFORMA_INVOICE"
    CERTIFICATE_OF_ORIGIN = "CERTIFICATE_OF_ORIGIN"
    UNKNOWN = "UNKNOWN"


class FieldSource(BaseModel):
    documentId: str
    documentVersionId: str
    page: int | None = Field(default=None, ge=1)
    evidenceText: str | None = None


class ExtractedFieldRecord(BaseModel):
    fieldKey: str
    fieldLabel: str
    section: Literal["header", "lineItem", "totals", "parties", "logistics"] = "header"
    lineItemIndex: int | None = None
    value: Any = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source: FieldSource
    reviewStatus: Literal["PENDING"] = "PENDING"


class RawAIExtractedItem(BaseModel):
    fieldKey: str
    fieldLabel: str
    section: Literal["header", "lineItem", "totals", "parties", "logistics"] = "header"
    lineItemIndex: int | None = None
    value: Any = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    page: int | None = Field(default=None, ge=1)
    evidenceText: str | None = None


class RawAIExtractionResponse(BaseModel):
    detectedDocumentType: SupportedDocumentType
    fields: list[RawAIExtractedItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


DOCUMENT_TYPE_REQUIRED_FIELDS: dict[SupportedDocumentType, list[tuple[str, str]]] = {
    SupportedDocumentType.PURCHASE_ORDER: [
        ("poNumber", "Purchase Order Number"),
        ("buyerName", "Buyer Name"),
        ("sellerName", "Seller / Exporter Name"),
        ("currency", "Currency"),
        ("totalAmount", "Total Amount"),
        ("lineItems", "Line Items"),
    ],
    SupportedDocumentType.COMMERCIAL_INVOICE: [
        ("invoiceNumber", "Invoice Number"),
        ("exporterName", "Exporter Name"),
        ("buyerName", "Buyer / Importer Name"),
        ("currency", "Invoice Currency"),
        ("grandTotal", "Grand Total"),
        ("lineItems", "Line Items"),
    ],
    SupportedDocumentType.PACKING_LIST: [
        ("packingListNumber", "Packing List Number"),
        ("exporterName", "Exporter Name"),
        ("buyerName", "Buyer Name"),
        ("totalPackages", "Total Packages"),
        ("totalNetWeight", "Total Net Weight"),
        ("totalGrossWeight", "Total Gross Weight"),
    ],
    SupportedDocumentType.PROFORMA_INVOICE: [
        ("proformaInvoiceNumber", "Proforma Invoice Number"),
        ("buyerName", "Buyer Name"),
        ("sellerName", "Seller Name"),
        ("currency", "Currency"),
        ("totalAmount", "Total Amount"),
    ],
    SupportedDocumentType.CERTIFICATE_OF_ORIGIN: [
        ("exporterName", "Exporter Name"),
        ("consigneeName", "Consignee Name"),
        ("countryOfOrigin", "Country of Origin"),
        ("countryOfDestination", "Country of Destination"),
    ],
}

DOCUMENT_TYPE_SCHEMA_GUIDANCE: dict[SupportedDocumentType, list[str]] = {
    SupportedDocumentType.PURCHASE_ORDER: [
        "poNumber", "poDate", "buyerName", "buyerAddress", "sellerName", "sellerAddress",
        "currency", "totalAmount", "deliveryDate", "deliveryAddress", "destinationCountry",
        "incoterm", "paymentTerms", "packagingDetails",
        "lineItems[].productName", "lineItems[].sku", "lineItems[].description",
        "lineItems[].quantity", "lineItems[].unitOfMeasurement", "lineItems[].unitPrice",
        "lineItems[].lineTotal"
    ],
    SupportedDocumentType.COMMERCIAL_INVOICE: [
        "invoiceNumber", "invoiceDate", "exporterName", "exporterAddress",
        "buyerName", "buyerAddress", "consigneeName", "notifyParty", "currency",
        "discounts", "charges", "taxes", "grandTotal", "countryOfOrigin",
        "destinationCountry", "incoterm", "paymentTerms",
        "lineItems[].productName", "lineItems[].hsCode", "lineItems[].quantity",
        "lineItems[].unitPrice", "lineItems[].lineTotal"
    ],
    SupportedDocumentType.PACKING_LIST: [
        "packingListNumber", "packingListDate", "exporterName", "buyerName",
        "invoiceReference", "shippingMarks", "totalPackages", "totalNetWeight",
        "totalGrossWeight", "weightUnit", "dimensions",
        "lineItems[].productDescription", "lineItems[].packageCount", "lineItems[].packageType",
        "lineItems[].quantity", "lineItems[].unitOfMeasurement", "lineItems[].netWeight",
        "lineItems[].grossWeight"
    ],
    SupportedDocumentType.PROFORMA_INVOICE: [
        "proformaInvoiceNumber", "proformaDate", "buyerName", "sellerName",
        "currency", "subtotal", "discounts", "charges", "totalAmount",
        "incoterm", "paymentTerms", "validityDate", "deliveryTerms",
        "lineItems[].productName", "lineItems[].quantity", "lineItems[].unitPrice"
    ],
    SupportedDocumentType.CERTIFICATE_OF_ORIGIN: [
        "certificateReferenceNumber", "exporterName", "consigneeName",
        "countryOfOrigin", "countryOfDestination", "transportDetails",
        "invoiceReference", "issuingAuthorityDetails",
        "lineItems[].productDescription", "lineItems[].hsCode",
        "lineItems[].quantity", "lineItems[].weight"
    ],
}
