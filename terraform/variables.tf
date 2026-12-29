variable "tenancy_ocid" {
  description = "OCID du tenancy Oracle Cloud"
  type        = string
}

variable "user_ocid" {
  description = "OCID de l'utilisateur Oracle Cloud"
  type        = string
}

variable "fingerprint" {
  description = "Empreinte (fingerprint) de la cle API OCI"
  type        = string
}

variable "private_key_path" {
  description = "Chemin local vers la cle privee API OCI (.pem)"
  type        = string
}

variable "region" {
  description = "Region OCI (ex: eu-madrid-1, eu-paris-1, eu-frankfurt-1)"
  type        = string
  default     = "eu-paris-1"
}

variable "compartment_ocid" {
  description = "OCID du compartiment OCI (souvent identique a tenancy_ocid)"
  type        = string
}

variable "ssh_public_key" {
  description = "Cle publique SSH pour acceder a la VM Ubuntu"
  type        = string
}

variable "instance_ocpus" {
  description = "Nombre de vCPU Ampere A1 (Always Free max: 4)"
  type        = number
  default     = 4
}

variable "instance_memory_gb" {
  description = "RAM en Go Ampere A1 (Always Free max: 24)"
  type        = number
  default     = 24
}

variable "boot_volume_size_gb" {
  description = "Taille du disque boot en Go (Always Free: jusqu'a 200 Go)"
  type        = number
  default     = 80
}

variable "repo_url" {
  description = "URL Git du projet OliveSmart"
  type        = string
  default     = "https://github.com/moadms/OliveSmart-Project.git"
}

variable "auth_user" {
  description = "Identifiant de connexion web OliveSmart"
  type        = string
  default     = "admin"
}

variable "auth_password" {
  description = "Mot de passe de connexion web OliveSmart"
  type        = string
  sensitive   = true
}
