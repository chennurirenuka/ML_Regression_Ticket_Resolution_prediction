from pydantic import BaseModel, Field

class TicketRequest(BaseModel):
    priority: str = Field(example="High")
    category: str = Field(example="Access Issue")
    subcategory: str = Field(example="Role Access")
    channel: str = Field(example="Email")
    assignment_group: str = Field(example="IAM Team")
    location: str = Field(example="Bengaluru")
    impact: str = Field(example="High")
    urgency: str = Field(example="High")
    requester_seniority: str = Field(example="VIP")
    shift: str = Field(example="Morning")
    day_of_week: str = Field(example="Monday")
    business_service_criticality: str = Field(example="Critical")
    month: int = Field(example=4)
    is_weekend: int = Field(example=0)
    reopened_count: int = Field(example=1)
    reassignment_count: int = Field(example=2)
    has_knowledge_article: int = Field(example=1)
    kb_article_views: int = Field(example=4)
    user_wait_time_hours: float = Field(example=3.5)
    ticket_age_hours: float = Field(example=6.0)
    past_similar_avg_resolution_hours: float = Field(example=10.0)
    number_of_related_incidents: int = Field(example=2)
    assigned_agent_experience_months: int = Field(example=18)
    backlog_queue_size: int = Field(example=25)
    sla_target_hours: float = Field(example=8.0)
    sentiment_score: float = Field(example=-0.45)
    description_length: int = Field(example=180)
    attachment_count: int = Field(example=1)

class PredictionResponse(BaseModel):
    predicted_resolution_time_hours: float
    message: str
